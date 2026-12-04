"""GPTAQ asymmetric-calibration update integrated with Brevitas GPxQ.

The update follows the official ICML 2025 implementation:
https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ
"""

import math
import warnings

import torch
from torch import Tensor

from ptq_interlayer.algorithms.gpxq import SUPPORTED_CONV_OP
from ptq_interlayer.algorithms.qronos import Qronos
from brevitas.graph.utils import is_conv_transposed

try:
    from torch.linalg import LinAlgError
except ImportError:
    LinAlgError = RuntimeError


class GPTAQ(Qronos):
    """GPTQ with asymmetric input-drift compensation."""

    def single_layer_update(self, percdamp=.01, c=1e4, alpha=.25):
        assert not self.layer.weight_quant.requires_quant_input, \
            "GPTAQ does not support weight quantizers requiring input metadata."
        setup_start = self.profiler.start()
        if hasattr(self.layer, 'allocate_params'):
            self.layer.allocate_params(self.layer)
        del self.B

        weight: Tensor = self.layer.weight.data
        dev = weight.device
        dtype = weight.dtype
        if isinstance(self.layer, SUPPORTED_CONV_OP):
            if is_conv_transposed(self.layer):
                weight = weight.transpose(1, 0)
            weight = weight.flatten(1)
        weight = weight.view(self.groups, -1, weight.shape[-1])

        # Qronos collects G = X_float X_quant^T and H = X_quant X_quant^T.
        d_xxt = self.G - self.H
        del self.G
        permutation_list = []
        for group_index in range(self.groups):
            dead = self.H[group_index].diag() == 0
            self.H[group_index, dead, dead] = 1
            weight[group_index, :, dead] = 0
            d_xxt[group_index, :, dead] = 0
            if self.act_order:
                perm = torch.argsort(self.H[group_index].diag(), descending=True)
                self.H[group_index] = self.H[group_index, perm, :][:, perm]
                d_xxt[group_index] = d_xxt[group_index, perm, :][:, perm]
            else:
                perm = torch.arange(self.columns, device=dev)
            permutation_list.append(perm.to(dev))
        self.profiler.stop('setup', setup_start)

        decomposition_start = self.profiler.start()
        h_inv = self.H.to(dev)
        diag = torch.arange(self.columns, device=dev)
        try:
            for group_index in range(self.groups):
                damp = percdamp * torch.mean(torch.diag(h_inv[group_index]))
                h_inv[group_index, diag, diag] += damp
                h_inv[group_index] = torch.linalg.cholesky(h_inv[group_index])
                h_inv[group_index] = torch.cholesky_inverse(h_inv[group_index])
                h_inv[group_index] = torch.linalg.cholesky(
                    h_inv[group_index] * c, upper=True) / math.sqrt(c)
        except LinAlgError:
            self.profiler.stop('matrix_decomposition', decomposition_start)
            warnings.warn(
                f'Failed to decompose H for GPTAQ layer {self.name}; '
                'increase calibration samples or damping.')
            return
        self.profiler.stop('matrix_decomposition', decomposition_start)

        compensation_start = self.profiler.start()
        d_xxt = d_xxt.to(dev)
        correction = alpha * torch.matmul(
            torch.triu(torch.matmul(d_xxt, h_inv.transpose(2, 1)), diagonal=1), h_inv)
        del d_xxt, self.H
        self.profiler.stop('interlayer_compensation', compensation_start)

        quantization_start = self.profiler.start()
        for block_start in range(0, self.columns, self.blocksize):
            block_end = min(block_start + self.blocksize, self.columns)
            count = block_end - block_start
            error_block = torch.zeros_like(
                weight[:, :, permutation_list[0][block_start:block_end]], dtype=torch.float32)
            for offset in range(count):
                quant_weights = self.get_quant_weights(offset, block_start, permutation_list)
                for group_index in range(self.groups):
                    perm = permutation_list[group_index]
                    position = block_start + offset
                    column = perm[position]
                    quant = quant_weights[group_index].to(torch.float32)
                    current = weight[group_index, :, column].to(torch.float32)
                    error = (current - quant) / h_inv[group_index, position, position]
                    error_block[group_index, :, offset] = error
                    future = perm[position:block_end]
                    weight[group_index, :, future] -= (
                        error.unsqueeze(1).matmul(
                            h_inv[group_index, position, position:block_end].unsqueeze(0))
                        - current.unsqueeze(1).matmul(
                            correction[group_index, position,
                                       position:block_end].unsqueeze(0))).to(dtype)

            for group_index in range(self.groups):
                perm = permutation_list[group_index]
                current_block = weight[
                    group_index, :, perm[block_start:block_end]].to(torch.float32)
                weight[group_index, :, perm[block_end:]] -= (
                    error_block[group_index].matmul(
                        h_inv[group_index, block_start:block_end, block_end:])
                    - current_block.matmul(
                        correction[group_index, block_start:block_end, block_end:])).to(dtype)
        self.profiler.stop('weight_quantization_error_diffusion', quantization_start)

        if hasattr(self.layer, 'offload_params'):
            self.layer.offload_params(self.layer)
        if self.create_weight_orig:
            self.layer.weight_orig = self.layer.weight_orig.cpu()
