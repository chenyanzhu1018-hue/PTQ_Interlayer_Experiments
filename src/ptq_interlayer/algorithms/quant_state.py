"""Compatibility helpers for temporarily returning plain tensors.

These helpers are present on the Brevitas Qronos development branch but are
not exported by every released Brevitas version. Keeping them locally makes
the experiment package independent of that unreleased API difference.
"""

from brevitas.proxy.parameter_quant import BiasQuantProxyFromInjectorBase
from brevitas.proxy.runtime_quant import ActQuantProxyFromInjectorBase
from brevitas.proxy.runtime_quant import ClampQuantProxyFromInjector
from brevitas.proxy.runtime_quant import TruncQuantProxyFromInjector


_BIAS_PROXIES = (BiasQuantProxyFromInjectorBase,)
_ACC_PROXIES = (TruncQuantProxyFromInjector, ClampQuantProxyFromInjector)


class DisableEnableQuantization:
    """Minimal released-Brevitas-compatible quantizer state controller."""

    @staticmethod
    def disable_act_quantization(model, is_training):
        for module in model.modules():
            if isinstance(module, (ActQuantProxyFromInjectorBase, *_ACC_PROXIES)):
                module.train(is_training)
                module.disable_quant = True

    @staticmethod
    def enable_act_quantization(model, is_training):
        for module in model.modules():
            if isinstance(module, (ActQuantProxyFromInjectorBase, *_ACC_PROXIES)):
                module.disable_quant = False
                module.train(is_training)

    @staticmethod
    def disable_bias_quantization(model, is_training):
        for module in model.modules():
            if isinstance(module, _BIAS_PROXIES):
                module.train(is_training)
                module.disable_quant = True

    @staticmethod
    def enable_bias_quantization(model, is_training):
        for module in model.modules():
            if isinstance(module, _BIAS_PROXIES):
                module.disable_quant = False
                module.train(is_training)


def disable_return_quant_tensor(model):
    previous_state = {}
    for module in model.modules():
        if hasattr(module, 'return_quant_tensor'):
            previous_state[module] = module.return_quant_tensor
            module.return_quant_tensor = False
    return previous_state


def restore_return_quant_tensor(model, previous_state):
    for module in model.modules():
        if hasattr(module, 'return_quant_tensor') and module in previous_state:
            module.return_quant_tensor = previous_state[module]
