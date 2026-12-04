import csv
import json
from pathlib import Path


def percentage(numerator, denominator):
    if numerator is None or denominator in (None, 0):
        return None
    return numerator / denominator * 100.0


def load_record(path, run):
    with Path(path).open(encoding='utf-8') as stream:
        result = json.load(stream)['results']
    profile = result.get('gpxq_profile') or {}
    ppl = result.get('float_ppl_test') if run.method == 'fp16' else result.get('quant_ppl_test')
    return {
        'run_id': run.run_id,
        'method': run.method,
        'weight_bit_width': run.bit_width,
        'repetition': run.repetition,
        'ppl': ppl,
        'quantization_time_s': result.get('quantization_total_time'),
        'peak_memory_mib': _mib(result.get('quantization_peak_memory_bytes')),
        'activation_collection_s': profile.get('activation_info_collection_time'),
        'matrix_build_s': profile.get('correlation_matrix_build_time'),
        'matrix_decomposition_s': profile.get('matrix_decomposition_time'),
        'quantization_error_diffusion_s': profile.get(
            'weight_quantization_error_diffusion_time'),
        'extra_interlayer_compensation_s': profile.get(
            'extra_interlayer_compensation_time'),
    }


def write_summary(output_dir, run_records):
    output_dir = Path(output_dir)
    records = [record for _, record in run_records]
    if not records:
        return
    with (output_dir / 'summary.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    by_key = {(run.method, run.bit_width, run.repetition): record
              for run, record in run_records}
    comparisons = {}
    for run, qronos in run_records:
        if run.method != 'qronos':
            continue
        gptq = by_key.get(('gptq', run.bit_width, run.repetition))
        if not gptq:
            continue
        comparisons[run.run_id] = {
            'ppl_gain_percent': percentage(gptq['ppl'] - qronos['ppl'], gptq['ppl']),
            'time_overhead_percent': percentage(
                qronos['quantization_time_s'] - gptq['quantization_time_s'],
                gptq['quantization_time_s']),
            'compensation_share_percent': percentage(
                qronos['extra_interlayer_compensation_s'], qronos['quantization_time_s']),
        }
    with (output_dir / 'comparisons.json').open('w', encoding='utf-8') as stream:
        json.dump(comparisons, stream, indent=2, ensure_ascii=False)


def _mib(value):
    return None if value is None else value / (1024 ** 2)
