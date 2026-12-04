import json
from pathlib import Path

import torch


def synchronize_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def summarize_profile(raw, total):
    raw = raw or {}
    quant_activation = raw.get('quant_activation_collection', 0.0)
    float_activation = raw.get('float_activation_collection', 0.0)
    hessian = raw.get('hessian_matrix_build', 0.0)
    cross = raw.get('cross_matrix_build', 0.0)
    correction = raw.get('interlayer_compensation', 0.0)
    return {
        'activation_info_collection_time': quant_activation + float_activation,
        'correlation_matrix_build_time': hessian + cross,
        'matrix_decomposition_time': raw.get('matrix_decomposition', 0.0),
        'weight_quantization_error_diffusion_time': raw.get(
            'weight_quantization_error_diffusion', 0.0),
        'extra_interlayer_compensation_time': float_activation + cross + correction,
        'interlayer_compensation_kernel_time': correction,
        'algorithm_total_time': total,
        'profiled_layers': int(raw.get('profiled_layers', 0)),
        'raw': raw,
    }


def write_json(path, configuration, results):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as stream:
        json.dump(
            {'configuration': configuration, 'results': results},
            stream,
            indent=2,
            ensure_ascii=False)
