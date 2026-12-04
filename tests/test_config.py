from pathlib import Path

from ptq_interlayer.config import ExperimentConfig


def test_default_experiment_matrix():
    config_path = Path(__file__).parents[1] / 'configs' / 'qwen3_1_7b_wikitext2.yaml'
    config = ExperimentConfig.load(config_path)
    runs = list(config.runs())
    assert len(runs) == 13  # one FP16 plus four quantized methods x three bit widths
    assert runs[0].run_id == 'fp16_fp16_r0'
    assert runs[-1].run_id == 'qronos_w2a16_r0'
