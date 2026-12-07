import torch
from torch import nn

from brevitas.nn import QuantLinear

from ptq_interlayer.engine import build_quantized_model


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(16, 16)

    def forward(self, inputs):
        return self.proj(inputs)

    def tie_weights(self):
        pass


def test_build_quantized_model_uses_quantizers_not_mapping_keys():
    model = TinyModel().eval()
    args = type('Args', (), {
        'weight_bit_width': 4,
        'weight_quant_type': 'sym',
        'weight_quant_granularity': 'per_group',
        'weight_group_size': 8,
    })()

    quantized = build_quantized_model(model, args, torch.float32)

    assert isinstance(quantized.proj, QuantLinear)
    assert quantized.proj.input_quant is not None
    assert not isinstance(quantized.proj.input_quant, str)
    assert not isinstance(quantized.proj.weight_quant, str)
    result = quantized(torch.randn(2, 16))
    assert result.shape == (2, 16)
