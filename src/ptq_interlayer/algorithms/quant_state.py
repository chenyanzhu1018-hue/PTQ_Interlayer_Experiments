"""Compatibility helpers for temporarily returning plain tensors.

These helpers are present on the Brevitas Qronos development branch but are
not exported by every released Brevitas version. Keeping them locally makes
the experiment package independent of that unreleased API difference.
"""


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
