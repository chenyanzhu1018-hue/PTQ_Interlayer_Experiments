# Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from copy import deepcopy
from accelerate.utils.operations import send_to_device
import torch
from tqdm import tqdm

from ptq_interlayer.algorithms.quant_state import DisableEnableQuantization
from ptq_interlayer.algorithms.quant_state import disable_return_quant_tensor
from ptq_interlayer.algorithms.quant_state import restore_return_quant_tensor
from ptq_interlayer.algorithms.qronos import Qronos
from ptq_interlayer.algorithms.gpfq import gpfq_mode
from ptq_interlayer.algorithms.gptq import GPTQ
from ptq_interlayer.algorithms.gptq import gptq_mode
from ptq_interlayer.algorithms.gptaq import GPTAQ
from brevitas.utils.python_utils import recurse_getattr
from brevitas.utils.torch_utils import StopFwdException


def _set_profile_enabled(gpxq, enabled):
    for optimizer in gpxq.gpxq_layers.values():
        optimizer.profiler.enabled = enabled


def _merge_profile(profile, gpxq):
    for optimizer in gpxq.gpxq_layers.values():
        for phase, elapsed in optimizer.profiler.times.items():
            profile[phase] = profile.get(phase, 0.0) + elapsed
        profile['profiled_layers'] = profile.get('profiled_layers', 0) + 1


def _model_device(model):
    """Return the device used to execute the model.

    Prefer the accelerate execution-device hook when available, otherwise use
    the device of the first model parameter or buffer.
    """
    if hasattr(model, '_hf_hook'):
        return model._hf_hook.execution_device

    for parameter in model.parameters():
        if parameter is not None:
            return parameter.device

    for buffer in model.buffers():
        if buffer is not None:
            return buffer.device

    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _gpxq_block_optimization_callback(block, gpxq, cached_args, cached_kwargs, update_kwargs):
    for _ in tqdm(range(gpxq.num_layers), desc="Layers", leave=False):
        for args, kwargs in zip(cached_args, cached_kwargs):
            block(*args, **kwargs)
        gpxq.update(**update_kwargs)


@torch.no_grad()
def block_optimization(
        model,
        dataloader,
        block_name,
        context_manager_func,
        context_manager_kwargs,
        update_kwargs,
        profile_enabled=False,
        block_optimization_callback=_gpxq_block_optimization_callback):
    disable_quant_inference = DisableEnableQuantization()
    cache_state = model.config.use_cache
    model.config.use_cache = False
    blocks = recurse_getattr(model, block_name)
    first_block = blocks[0]
    cached_args, cached_kwargs = [], []
    profile = {}

    # Intercept input to first block
    def intercept_input(module, args, kwargs):
        args = send_to_device(args, 'cpu')
        kwargs = send_to_device(kwargs, 'cpu')
        cached_args.append(args)
        cached_kwargs.append(kwargs)
        raise StopFwdException

    # Intercept output from block N-1 to set it as input to block N
    def intercept_output(module, args, kwargs, output):
        if isinstance(output, tuple):
            output = output[0]
        output = send_to_device(output, 'cpu')
        cached_args.append((output,))
        cached_kwargs.append({})
        raise StopFwdException

    # Collect input to first block
    if not context_manager_kwargs.get('use_quant_activations', True):
        return_quant_tensor_state = disable_return_quant_tensor(model)
        disable_quant_inference.disable_act_quantization(model, is_training=model.training)
        disable_quant_inference.disable_bias_quantization(model, is_training=model.training)

    hook = first_block.register_forward_pre_hook(intercept_input, with_kwargs=True)
    for inps in dataloader:
        try:
            model(**inps)
        except StopFwdException:
            pass
    hook.remove()

    if not context_manager_kwargs.get('use_quant_activations', True):
        disable_quant_inference.enable_act_quantization(model, is_training=model.training)
        disable_quant_inference.enable_bias_quantization(model, is_training=model.training)
        restore_return_quant_tensor(model, return_quant_tensor_state)

    # Iterate through all the blocks
    for index, block in tqdm(enumerate(blocks), desc="Blocks", total=len(blocks)):
        block_device = _model_device(block)
        with context_manager_func(block, **context_manager_kwargs) as gpxq:
            _set_profile_enabled(gpxq, profile_enabled)

            for args, kwargs in zip(cached_args, cached_kwargs):
                args = send_to_device(args, block_device)
                kwargs = send_to_device(kwargs, block_device)

            block_optimization_callback(block, gpxq, cached_args, cached_kwargs, update_kwargs)
            _merge_profile(profile, gpxq)

        if index < len(blocks) - 1:
            # Once the block is done, we need to update the input to the next block
            past_cached_args, past_cached_kwargs = deepcopy(cached_args), deepcopy(cached_kwargs)
            cached_args, cached_kwargs = [], []
            hook = block.register_forward_hook(intercept_output, with_kwargs=True)

            if not context_manager_kwargs.get('use_quant_activations', True):
                return_quant_tensor_state = disable_return_quant_tensor(model)
                disable_quant_inference.disable_act_quantization(model, is_training=model.training)
                disable_quant_inference.disable_bias_quantization(model, is_training=model.training)

            for args, kwargs in zip(past_cached_args, past_cached_kwargs):
                try:
                    block_device = _model_device(block)
                    args = send_to_device(args, block_device)
                    kwargs = send_to_device(kwargs, block_device)
                    block(*args, **kwargs)
                except StopFwdException:
                    pass

            if not context_manager_kwargs.get('use_quant_activations', True):
                disable_quant_inference.enable_act_quantization(model, is_training=model.training)
                disable_quant_inference.enable_bias_quantization(model, is_training=model.training)
                restore_return_quant_tensor(model, return_quant_tensor_state)

            hook.remove()
    # Restore cache state
    model.config.use_cache = cache_state
    return profile


@torch.no_grad()
def apply_gptq(
        model,
        dataloader,
        act_order=True,
        use_quant_activations=False,
        create_weight_orig=False,
        group_of_parallel_layers=None,
        block_name=None,
        percdamp=.01,
        profile_enabled=False):
    gptq_class = GPTQ
    if block_name is not None:
        context_manager_kwargs = {
            'act_order': act_order,
            'group_of_parallel_layers': group_of_parallel_layers,
            'create_weight_orig': create_weight_orig,
            'use_quant_activations': use_quant_activations,
            'gptq_class': gptq_class}
        return block_optimization(
            model,
            dataloader,
            block_name,
            gptq_mode,
            context_manager_kwargs,
            {'percdamp': percdamp},
            profile_enabled=profile_enabled)
    else:
        profile = {}
        with gptq_mode(model,
                       use_quant_activations=use_quant_activations,
                       group_of_parallel_layers=group_of_parallel_layers,
                       act_order=act_order,
                       create_weight_orig=create_weight_orig,
                       gptq_class=gptq_class) as gptq:
            _set_profile_enabled(gptq, profile_enabled)
            gptq_model = gptq.model
            for _ in tqdm(range(gptq.num_layers)):
                for inps in dataloader:
                    gptq_model(**inps)
                gptq.update(percdamp=percdamp)
            _merge_profile(profile, gptq)
        return profile


def _gpfq_callback(
        model,
        dataloader,
        act_order=True,
        group_of_parallel_layers=None,
        block_name=None,
        gpfq_class=None,
        profile_enabled=False,
        **kwargs):
    if block_name is not None:
        context_manager_kwargs = {
            'act_order': act_order,
            'group_of_parallel_layers': group_of_parallel_layers,
            'create_weight_orig': True,
            'gpfq_class': gpfq_class}
        return block_optimization(
            model,
            dataloader,
            block_name,
            gpfq_mode,
            context_manager_kwargs,
            update_kwargs=kwargs,
            profile_enabled=profile_enabled)
    else:
        profile = {}
        with gpfq_mode(model,
                       act_order=act_order,
                       group_of_parallel_layers=group_of_parallel_layers,
                       create_weight_orig=True,
                       gpfq_class=gpfq_class) as gpfq:
            _set_profile_enabled(gpfq, profile_enabled)
            gpfq_model = gpfq.model
            for _ in tqdm(range(gpfq.num_layers)):
                for inps in dataloader:
                    gpfq_model(**inps)
                gpfq.update()
            _merge_profile(profile, gpfq)
        return profile


@torch.no_grad()
def apply_qronos(
        model,
        dataloader,
        act_order=True,
        group_of_parallel_layers=None,
        block_name=None,
        percdamp=1e-5,
        profile_enabled=False):
    # We use the GPFQ callback, which uses two forward passes
    return _gpfq_callback(
        model,
        dataloader,
        act_order=act_order,
        group_of_parallel_layers=group_of_parallel_layers,
        block_name=block_name,
        gpfq_class=Qronos,
        profile_enabled=profile_enabled,
        percdamp=percdamp)


@torch.no_grad()
def apply_gptaq(
        model,
        dataloader,
        act_order=True,
        group_of_parallel_layers=None,
        block_name=None,
        percdamp=.01,
        alpha=.25,
        profile_enabled=False):
    return _gpfq_callback(
        model,
        dataloader,
        act_order=act_order,
        group_of_parallel_layers=group_of_parallel_layers,
        block_name=block_name,
        gpfq_class=GPTAQ,
        profile_enabled=profile_enabled,
        percdamp=percdamp,
        alpha=alpha)
