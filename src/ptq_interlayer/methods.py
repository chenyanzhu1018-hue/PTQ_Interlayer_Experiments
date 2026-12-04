"""Translate method-neutral experiment config into backend CLI arguments."""

METHOD_FLAGS = {
    'fp16': ('--no-quantize',),
    'rtn': (),
    'gptq': ('--gptq',),
    'gptaq': ('--gptaq',),
    'qronos': ('--qronos',),
}


def backend_args(config, run, metrics_path):
    raw = config.raw
    model = raw['model']
    data = raw['data']
    quant = raw['quantization']
    args = [
        '--model', model['id'],
        '--dtype', model['dtype'],
        '--dataset', data['name'],
        '--eval',
        '--eval-split', data['evaluation_split'],
        '--ppl-mode', 'standard',
        '--seed', str(data['seed']),
        '--nsamples', str(data['calibration_samples']),
        '--seqlen', str(data['sequence_length']),
        '--weight-group-size', str(quant['group_size']),
        '--weight-quant-granularity', quant['granularity'],
        '--gpxq-block-name', quant['block_name'],
        '--metrics-output', str(metrics_path),
        *METHOD_FLAGS[run.method],
    ]
    if quant.get('activation_order', False):
        args.append('--gpxq-act-order')
    if quant.get('symmetric', True):
        args.extend(['--weight-quant-type', 'sym'])
    else:
        args.extend(['--weight-quant-type', 'asym'])
    if run.bit_width is not None:
        args.extend(['--weight-bit-width', str(run.bit_width), '--skip-float-eval'])
    if raw.get('measurement', {}).get('profile_phases', False):
        args.append('--gpxq-profile')

    algorithm = raw.get('algorithms', {}).get(run.method, {})
    if 'percdamp' in algorithm:
        args.extend(['--gpxq-percdamp', str(algorithm['percdamp'])])
    if run.method == 'gptaq' and 'alpha' in algorithm:
        args.extend(['--gptaq-alpha', str(algorithm['alpha'])])
    return args
