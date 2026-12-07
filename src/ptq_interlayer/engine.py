"""Self-contained W-only LLM PTQ backend for the graduation experiments."""

import argparse
import inspect
import time
import warnings

import torch
from transformers import AutoModelForCausalLM
from transformers import AutoTokenizer

from brevitas.export.inference.manager import quant_inference_mode
from brevitas.graph.quantize import layerwise_quantize
from brevitas.graph.utils import remove_weight_orig
from brevitas_examples.common.accelerate_utils.accelerate import offload_model
from brevitas_examples.common.accelerate_utils.accelerate import remove_hooks
from brevitas_examples.common.generative.quantize import generate_quant_maps
from brevitas_examples.common.generative.quantize import generate_quantizers

from ptq_interlayer.algorithms.apply import apply_gptaq
from ptq_interlayer.algorithms.apply import apply_gptq
from ptq_interlayer.algorithms.apply import apply_qronos
from ptq_interlayer.data import load_wikitext2
from ptq_interlayer.evaluate import perplexity
from ptq_interlayer.measurement import summarize_profile
from ptq_interlayer.measurement import synchronize_cuda
from ptq_interlayer.measurement import write_json


QUANTIZER_NAMES = (
    'linear_input_quant',
    'weight_quant',
    'input_quant',
    'q_scaled_quant',
    'k_transposed_quant',
    'v_quant',
    'attn_output_weights_quant',
)


def call_with_supported_kwargs(function, **kwargs):
    """Call a version-varying Brevitas helper with supported keyword arguments."""
    signature = inspect.signature(function)
    if any(parameter.kind == inspect.Parameter.VAR_KEYWORD
           for parameter in signature.parameters.values()):
        return function(**kwargs)
    supported = {name: value for name, value in kwargs.items()
                 if name in signature.parameters}
    ignored = sorted(set(kwargs) - set(supported))
    if ignored:
        warnings.warn(
            f'{function.__name__} from the installed Brevitas version does not support '
            f'these optional arguments; ignoring them: {", ".join(ignored)}')
    return function(**supported)


def create_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--dtype', choices=['float16', 'bfloat16', 'float32'], default='float16')
    parser.add_argument('--dataset', choices=['wikitext2'], default='wikitext2')
    parser.add_argument('--eval', action='store_true')
    parser.add_argument('--eval-split', choices=['validation', 'test'], default='test')
    parser.add_argument('--ppl-mode', choices=['standard'], default='standard')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--nsamples', type=int, default=32)
    parser.add_argument('--seqlen', type=int, default=512)
    parser.add_argument('--weight-bit-width', type=int, choices=[2, 3, 4], default=4)
    parser.add_argument('--weight-group-size', type=int, default=128)
    parser.add_argument('--weight-quant-granularity', choices=['per_group'], default='per_group')
    parser.add_argument('--weight-quant-type', choices=['sym', 'asym'], default='sym')
    parser.add_argument('--gpxq-block-name', default='model.layers')
    parser.add_argument('--gpxq-act-order', action='store_true')
    parser.add_argument('--gpxq-percdamp', type=float, default=.01)
    parser.add_argument('--gptaq-alpha', type=float, default=.25)
    parser.add_argument('--gpxq-profile', action='store_true')
    parser.add_argument('--metrics-output', required=True)
    parser.add_argument('--skip-float-eval', action='store_true')
    parser.add_argument('--no-quantize', action='store_true')
    methods = parser.add_mutually_exclusive_group()
    methods.add_argument('--gptq', action='store_true')
    methods.add_argument('--gptaq', action='store_true')
    methods.add_argument('--qronos', action='store_true')
    return parser


def build_quantized_model(model, args, dtype):
    """Build quantized layers without the buggy Brevitas 0.13.4 convenience wrapper.

    In Brevitas 0.13.4, ``generate_quantizers`` returns a dict. The installed
    ``quantize_model`` helper unpacks that dict as a tuple, passing dictionary
    keys such as ``'linear_input_quant'`` as quantizer values to QuantLinear.
    Normalize the return value explicitly and construct the layer map ourselves.
    """
    quantizer_kwargs = dict(
        weight_bit_width=args.weight_bit_width,
        weight_param_method='stats',
        weight_scale_precision='float_scale',
        weight_quant_type=args.weight_quant_type,
        weight_quant_granularity=args.weight_quant_granularity,
        weight_group_size=args.weight_group_size,
        quantize_weight_zero_point=False,
        weight_quant_format='int',
        input_bit_width=None,
        input_quant_format='int',
        input_scale_precision='float_scale',
        input_scale_type='static',
        input_param_method='stats',
        input_quant_type='asym',
        input_quant_granularity='per_tensor',
        input_group_size=64,
        quantize_input_zero_point=False,
        weight_kwargs={'beta': 1.0},
        input_kwargs=None,
        scaling_min_val=1e-4,
    )
    quantizers = call_with_supported_kwargs(generate_quantizers, **quantizer_kwargs)
    if not isinstance(quantizers, dict):
        # Older supported Brevitas releases may return the same values as a tuple.
        quantizers = dict(zip(QUANTIZER_NAMES, quantizers))

    layer_map = call_with_supported_kwargs(
        generate_quant_maps,
        **quantizers,
        dtype=dtype,
        device=next(model.parameters()).device,
        quantize_embedding=False,
    )
    model = layerwise_quantize(
        model=model,
        compute_layer_map=layer_map,
        name_blacklist=['lm_head', 'embed_out'],
    )
    model.tie_weights()
    return model.eval()


def run(args):
    torch.manual_seed(args.seed)
    dtype = getattr(torch, args.dtype)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    calibration = load_wikitext2(
        tokenizer, 'train', args.nsamples, args.seqlen, args.seed)
    evaluation = load_wikitext2(
        tokenizer, args.eval_split, args.nsamples, args.seqlen, args.seed)

    float_ppl = None
    if args.eval and not args.skip_float_eval:
        model = offload_model(model)
        float_ppl = perplexity(model, evaluation)
        remove_hooks(model)

    if args.no_quantize:
        results = {'float_ppl_test': float_ppl, 'quant_ppl_test': None}
        write_json(args.metrics_output, vars(args), results)
        return results

    synchronize_cuda()
    baseline = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    setup_start = time.perf_counter()
    model = build_quantized_model(model, args, dtype)
    model = offload_model(model)
    with torch.no_grad():
        model(**calibration[0])
    synchronize_cuda()
    setup_time = time.perf_counter() - setup_start

    raw_profile = None
    algorithm_time = 0.0
    algorithm = None
    if args.gptq:
        algorithm = apply_gptq
    elif args.gptaq:
        algorithm = apply_gptaq
    elif args.qronos:
        algorithm = apply_qronos
    if algorithm is not None:
        kwargs = dict(
            act_order=args.gpxq_act_order,
            block_name=args.gpxq_block_name,
            profile_enabled=args.gpxq_profile,
            percdamp=args.gpxq_percdamp)
        if args.gptaq:
            kwargs.update(alpha=args.gptaq_alpha)
        start = time.perf_counter()
        raw_profile = algorithm(model, calibration, **kwargs)
        synchronize_cuda()
        algorithm_time = time.perf_counter() - start

    peak = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
    remove_weight_orig(model)
    quant_ppl = None
    if args.eval:
        with quant_inference_mode(model):
            model(**calibration[0])
            quant_ppl = perplexity(model, evaluation)
    profile = summarize_profile(raw_profile, algorithm_time) if args.gpxq_profile else None
    results = {
        'float_ppl_test': float_ppl,
        'quant_ppl_test': quant_ppl,
        'quantization_setup_time': setup_time,
        'gpxq_time': algorithm_time or None,
        'quantization_total_time': setup_time + algorithm_time,
        'quantization_peak_memory_bytes': peak,
        'quantization_peak_memory_delta_bytes': None if peak is None else max(0, peak - baseline),
        'gpxq_profile': profile,
    }
    write_json(args.metrics_output, vars(args), results)
    return results


def main(argv=None):
    args = create_parser().parse_args(argv)
    results = run(args)
    print(results)


if __name__ == '__main__':
    main()
