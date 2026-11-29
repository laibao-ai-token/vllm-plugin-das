# SPDX-License-Identifier: Apache-2.0
"""Fuse fixed DeepEP padding masking into the native token-INT8 arithmetic."""
import torch
from vllm.triton_utils import tl, triton
from vllm.model_executor.layers.quantization.utils.int8_utils import round_int8


@triton.jit
def _quantize_fixed_ht_rows(
    X, IDS, Q, S,
    STRIDE_X: tl.constexpr, STRIDE_IDS: tl.constexpr, STRIDE_ROUTE: tl.constexpr,
    N: tl.constexpr, TOPK: tl.constexpr,
    BLOCK: tl.constexpr, ROUTES: tl.constexpr,
):
    row = tl.program_id(0)
    routes = tl.arange(0, ROUTES)
    ids = tl.load(IDS + row * STRIDE_IDS + routes * STRIDE_ROUTE,
                  routes < TOPK, other=-1)
    live = tl.sum((ids != -1).to(tl.int32), 0) > 0
    cols = tl.arange(0, BLOCK)
    # DeepEP leaves unused BF16 payload uninitialized. Match masked_fill_(0)
    # without reading it or writing a second full activation buffer.
    x = tl.load(X + row * STRIDE_X + cols,
                live & (cols < N), other=0.).to(tl.float32)
    # Preserve vLLM int8_utils._per_token_quant_int8's floor, reciprocal,
    # scale division and platform-selected integer rounding operation.
    absmax = tl.maximum(tl.max(tl.abs(x)), 1e-10)
    scale = absmax / 127
    quantized = round_int8(x * (127 / absmax))
    tl.store(Q + row * N + cols, quantized, cols < N)
    tl.store(S + row, scale)


def quantize_fixed_ht_rows(x, route_ids):
    if (x.ndim != 2 or x.shape[1] < 1
            or x.dtype not in (torch.bfloat16, torch.float16, torch.float32)
            or x.device.type != 'cuda' or route_ids.device != x.device
            or route_ids.ndim != 2 or route_ids.shape[0] != x.shape[0]
            or route_ids.shape[1] < 1
            or route_ids.dtype not in (torch.int32, torch.int64)):
        raise ValueError('Fixed HT quantization requires device float rows and matching route IDs')
    x = x.contiguous()
    rows, width = x.shape
    quantized = torch.empty((rows, width), dtype=torch.int8, device=x.device)
    scales = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    if rows:
        block = triton.next_power_of_2(width)
        _quantize_fixed_ht_rows[(rows,)](
            x, route_ids, quantized, scales,
            x.stride(0), route_ids.stride(0), route_ids.stride(1),
            width, route_ids.shape[1], block,
            triton.next_power_of_2(route_ids.shape[1]),
            num_warps=min(max(block // 256, 1), 8), num_stages=1,
        )
    return quantized, scales
