"""Compatibility helpers for temporarily changing quantizer state.

Released Brevitas versions expose parameter quantization controls through
``QuantizationStatusManager`` rather than the development-branch
``DisableEnableQuantization`` helper. Keep the small local controller used by
this project compatible with both weight and bias proxies.
"""

from brevitas.proxy.parameter_quant import BiasQuantProxyFromInjectorBase
from brevitas.proxy.parameter_quant import WeightQuantProxyFromInjectorBase
from brevitas.proxy.runtime_quant import ActQuantProxyFromInjectorBase
from brevitas.proxy.runtime_quant import ClampQuantProxyFromInjector
from brevitas.proxy.runtime_quant import TruncQuantProxyFromInjector


_BIAS_PROXIES = (BiasQuantProxyFromInjectorBase,)
_WEIGHT_PROXIES = (WeightQuantProxyFromInjectorBase,)
_PARAM_PROXIES = _WEIGHT_PROXIES + _BIAS_PROXIES
_ACC_PROXIES = (TruncQuantProxyFromInjector, ClampQuantProxyFromInjector)


def _set_proxy_quantization(model, proxy_types, disabled, is_training):
    """Set quantization state for selected proxies and return their old states."""
    previous_state = {}
    for module in model.modules():
        if isinstance(module, proxy_types):
            previous_state[module] = module.disable_quant
            module.train(is_training)
            module.disable_quant = disabled
    return previous_state


def _restore_proxy_quantization(model, proxy_types, previous_state, is_training):
    for module in model.modules():
        if isinstance(module, proxy_types) and module in previous_state:
            module.train(is_training)
            module.disable_quant = previous_state[module]


class DisableEnableQuantization:
    """Released-Brevitas-compatible quantizer state controller."""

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
    def disable_param_quantization(model, is_training):
        return _set_proxy_quantization(model, _PARAM_PROXIES, True, is_training)

    @staticmethod
    def enable_param_quantization(model, is_training):
        _set_proxy_quantization(model, _PARAM_PROXIES, False, is_training)

    @staticmethod
    def restore_param_quantization(model, previous_state, is_training):
        _restore_proxy_quantization(model, _PARAM_PROXIES, previous_state, is_training)

    @staticmethod
    def disable_weight_quantization(model, is_training):
        return _set_proxy_quantization(model, _WEIGHT_PROXIES, True, is_training)

    @staticmethod
    def enable_weight_quantization(model, is_training):
        _set_proxy_quantization(model, _WEIGHT_PROXIES, False, is_training)

    @staticmethod
    def disable_bias_quantization(model, is_training):
        return _set_proxy_quantization(model, _BIAS_PROXIES, True, is_training)

    @staticmethod
    def enable_bias_quantization(model, is_training):
        _set_proxy_quantization(model, _BIAS_PROXIES, False, is_training)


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
