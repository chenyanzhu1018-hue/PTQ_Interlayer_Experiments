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
    hook = getattr(model, '_hf_hook', None)
    if hook is not None and getattr(hook, 'execution_device', None) is not None:
        return hook.execution_device

    for parameter in model.parameters():
        return parameter.device

    for buffer in model.buffers():
        return buffer.device

    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _move_cached_inputs(cached_args, cached_kwargs, device):
    """Move cached inputs to a block's device without mutating CPU caches."""
    return (
        [send_to_device(args, device) for args in cached_args],
        [send_to_device(kwargs, device) for kwargs in cached_kwargs],
    )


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
    if len(blocks) == 0:
        model.config.use_cache = cache_state
        raise ValueError(f'No transformer blocks found at {block_name!r}.')

    first_block = blocks[0]
    cached_args, cached_kwargs = [], []
    profile = {}
    quantization_disabled = False
    return_quant_tensor_state = None
    active_hook = None

    def disable_activation_quantization():
        nonlocal quantization_disabled, return_quant_tensor_state
        if not context_manager_kwargs.get('use_quant_activations', True):
            return_quant_tensor_state = disable_return_quant_tensor(model)
            disable_quant_inference.disable_act_quantization(model, is_training=model.training)
            disable_quant_inference.disable_bias_quantization(model, is_training=model.training)
            quantization_disabled = True

    def restore_activation_quantization():
        nonlocal quantization_disabled
        if quantization_disabled:
            disable_quant_inference.enable_act_quantization(model, is_training=model.training)
            disable_quant_inference.enable_bias_quantization(model, is_training=model.training)
            restore_return_quant_tensor(model, return_quant_tensor_state)
            quantization_disabled = False

    def intercept_input(module, args, kwargs):
        cached_args.append(send_to_device(args, 'cpu'))
        cached_kwargs.append(send_to_device(kwargs, 'cpu'))
        raise StopFwdException

    def intercept_output(module, args, kwargs, output):
        # The next transformer block receives the prior block's hidden state,
        # while masks/position embeddings and other auxiliary inputs are shared.
        hidden_states = output[0] if isinstance(output, tuple) else output
        next_args = (send_to_device(hidden_states, 'cpu'), *send_to_device(args[1:], 'cpu'))
        next_kwargs = dict(kwargs)
        # Avoid passing hidden_states twice if the model invoked this block by
        # keyword; the newly produced hidden state is supplied positionally.
        next_kwargs.pop('hidden_states', None)
        cached_args.append(next_args)
        cached_kwargs.append(send_to_device(next_kwargs, 'cpu'))
        raise StopFwdException

    try:
        disable_activation_quantization()
        active_hook = first_block.register_forward_pre_hook(intercept_input, with_kwargs=True)
        for inps in dataloader:
            try:
                model(**inps)
            except StopFwdException:
                pass
        active_hook.remove()
        active_hook = None
        restore_activation_quantization()

        if not cached_args:
            raise ValueError('Calibration dataloader produced no transformer-block inputs.')
        if len(cached_args) != len(cached_kwargs):
            raise RuntimeError('Cached positional and keyword inputs are misaligned.')

        for index, block in tqdm(enumerate(blocks), desc="Blocks", total=len(blocks)):
            block_device = _model_device(block)
            with context_manager_func(block, **context_manager_kwargs) as gpxq:
                _set_profile_enabled(gpxq, profile_enabled)
                device_args, device_kwargs = _move_cached_inputs(
                    cached_args, cached_kwargs, block_device)
                block_optimization_callback(
                    block, gpxq, device_args, device_kwargs, update_kwargs)
                _merge_profile(profile, gpxq)

            if index < len(blocks) - 1:
                # Run the optimized block again on calibration inputs and cache
                # its output as input to the next block.
                past_cached_args = deepcopy(cached_args)
                past_cached_kwargs = deepcopy(cached_kwargs)
                cached_args, cached_kwargs = [], []
                active_hook = block.register_forward_hook(
                    intercept_output, with_kwargs=True)

                try:
                    disable_activation_quantization()
                    device_args, device_kwargs = _move_cached_inputs(
                        past_cached_args, past_cached_kwargs, block_device)
                    for args, kwargs in zip(device_args, device_kwargs):
                        try:
                            block(*args, **kwargs)
                        except StopFwdException:
                            pass
                finally:
                    active_hook.remove()
                    active_hook = None
                    restore_activation_quantization()

                if len(cached_args) != len(past_cached_args):
                    raise RuntimeError(
                        'Transformer block produced a different number of cached outputs '
                        'than calibration inputs.')

        return profile
    finally:
        if active_hook is not None:
            active_hook.remove()
        restore_activation_quantization()
        model.config.use_cache = cache_state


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
