# SPDX-License-Identifier: Apache-2.0
"""Owned public DeepEP prepare adapters; official classes remain unchanged."""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
import torch
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.fused_moe import modular_kernel as mk
from vllm.model_executor.layers.fused_moe.prepare_finalize.deepep_ht import DeepEPHTPrepareAndFinalize
from vllm.model_executor.layers.fused_moe.prepare_finalize.deepep_ll import DeepEPLLPrepareAndFinalize
from vllm.model_executor.layers.fused_moe.utils import (
    count_expert_num_tokens,
    moe_kernel_quantize_input,
    normalize_batched_scales_shape,
)
from vllm.v1.worker.ubatching import dbo_current_ubatch_id, dbo_enabled


_fixed_ht_batch_capacity: ContextVar[int | None] = ContextVar(
    "w4a8_fixed_ht_batch_capacity", default=None,
)
_fixed_ht_replay: ContextVar[tuple[object | None, int]] = ContextVar(
    "w4a8_fixed_ht_replay", default=(None, 1),
)


@contextmanager
def fixed_ht_batch_capacity(capacity, replay_layers=None, replay_copies=1):
    token = _fixed_ht_batch_capacity.set(capacity)
    replay_token = _fixed_ht_replay.set((replay_layers, replay_copies))
    try:
        yield
    finally:
        _fixed_ht_replay.reset(replay_token)
        _fixed_ht_batch_capacity.reset(token)


class FixedHTExpertTokens(mk.ExpertTokensMetadata):
    """Receive routes and counts are indexed by the local physical expert."""


class FixedHTInt8ExpertTokens(FixedHTExpertTokens):
    """Padding rows have route IDs of -1 and an unspecified INT8 payload."""


def _check_quant(config):
    if config.quant_dtype != torch.int8 or not config.per_act_token_quant or config.block_shape is not None:
        raise ValueError('HCU CT W4A8 requires dynamic per-token INT8 preparation')


def _quantize_ht_rows(x):
    if x.shape[0] == 0:
        return x.to(torch.int8), torch.empty((0, 1), dtype=torch.float32, device=x.device)
    q, scale = moe_kernel_quantize_input(
        x, None, quant_dtype=torch.int8, per_act_token_quant=True, block_shape=None,
    )
    if scale.ndim == 1:
        scale = scale.unsqueeze(-1)
    return q, scale


def _check_ht_quantized(q, scale, shape, device):
    if (not isinstance(q, torch.Tensor) or not isinstance(scale, torch.Tensor)
            or q.dtype != torch.int8 or tuple(q.shape) != shape or q.device != device
            or scale.dtype != torch.float32 or scale.device != device
            or tuple(scale.shape) != (shape[0], 1)):
        raise RuntimeError('HCU HT requires INT8 data and one FP32 scale per token')


class HcuCTHTPrepareAndFinalize(DeepEPHTPrepareAndFinalize):
    """DeepEP HT with per-token INT8 quantization and native combine."""

    def __init__(self, *args, fixed_receive_tokens=None, fixed_sender_int8=False,
                 fuse_combine_gather=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.fixed_receive_tokens = fixed_receive_tokens
        self.fixed_sender_int8 = fixed_sender_int8
        self.fuse_combine_gather = fuse_combine_gather
        self._pending_gather = None
        if fuse_combine_gather and (
                not callable(getattr(self.buffer, "combine_gather", None))
                or self.buffer.runtime.get_num_rdma_ranks() != 1):
            raise ValueError("Fixed HT combine_gather requires the native intranode API")

    def defer_combine_gather(self, data, inverse, topk_ids, weights):
        if self._pending_gather is not None:
            raise RuntimeError("Fixed HT gather packet was not consumed")
        # Invalid routes never read an unspecified scatter inverse entry.
        inverse = inverse.masked_fill(topk_ids.lt(0), 0)
        self._pending_gather = [data, inverse, topk_ids.to(torch.int64).contiguous(), weights]

    def _finalize(self, output, fused_expert_output, topk_weights, topk_ids,
                  apply_router_weight_on_input, weight_and_reduce_impl, do_async):
        packet = self._pending_gather
        if packet is None:
            return super()._finalize(output, fused_expert_output, topk_weights,
                topk_ids, apply_router_weight_on_input, weight_and_reduce_impl, do_async)
        self._pending_gather = None
        if dbo_enabled():
            raise RuntimeError("Fixed HT combine_gather requires a single ubatch")
        handle = self.handles[dbo_current_ubatch_id()]
        if handle is None:
            raise RuntimeError("Fixed HT gather packet has no dispatch handle")
        data, inverse, ids, weights = packet
        combined, _, event = self.buffer.combine_gather(
            x=data, handle=handle, gather_index=inverse,
            gather_topk_ids=ids, gather_weights=weights,
            config=self._get_combine_config(), previous_event=self.buffer.capture(),
            async_finish=do_async, allocate_on_comm_stream=False)

        def receive():
            if event.event is not None:
                event.current_stream_wait()
            output.copy_(combined, non_blocking=True)
            # Hold all gather inputs until the main-stream dependency is queued.
            packet.clear()

        if do_async:
            return receive
        receive()
        return None

    def prepare_async(self, a1, topk_weights, topk_ids, num_experts, expert_map,
                      apply_router_weight_on_input, quant_config, defer_input_quant=False):
        _check_quant(quant_config)
        if defer_input_quant:
            raise ValueError('HCU CT experts consume quantized inputs')
        batch_capacity = _fixed_ht_batch_capacity.get()
        if self.fixed_receive_tokens is not None and batch_capacity is not None:
            replay_layers, copies = _fixed_ht_replay.get()
            replay_batch = getattr(replay_layers, "replay_batch", None)
            kept = getattr(replay_batch, "num_padded", None)
            if (type(kept) is int and kept > 0
                    and get_forward_context().attn_metadata
                    is replay_batch.forward_context.attn_metadata):
                # Core publishes the same global kept count on every PCP rank.
                # Its padding rows carry route IDs of -1; unsharded decodes
                # conservatively retain a copy for every dispatcher.
                batch_capacity = min(batch_capacity, kept * copies)
        if self.fixed_receive_tokens is None or batch_capacity is None:
            receiver = super().prepare_async(a1, topk_weights, topk_ids, num_experts,
                expert_map, apply_router_weight_on_input, quant_config, defer_input_quant=True)
        else:
            if not 0 < batch_capacity <= self.fixed_receive_tokens:
                raise ValueError("W4A8 DeepEP HT batch exceeds the profiled receive capacity")
            receiver = self._dispatch_fixed(
                a1, topk_weights, topk_ids, num_experts, apply_router_weight_on_input,
                batch_capacity,
            )

        def receive():
            x, scale, meta, ids, weights = receiver()
            if isinstance(meta, FixedHTInt8ExpertTokens):
                return x, scale, meta, ids, weights
            if isinstance(meta, FixedHTExpertTokens):
                from .ct_w4a8_ht_quant_triton import quantize_fixed_ht_rows

                q, scale = quantize_fixed_ht_rows(x, ids)
            else:
                q, scale = _quantize_ht_rows(x)
            _check_ht_quantized(q, scale, tuple(x.shape), x.device)
            return q, scale, meta, ids, weights
        return receive

    def _dispatch_fixed(self, a1, topk_weights, topk_ids, num_experts,
                        apply_router_weight_on_input, capacity):
        if dbo_enabled():
            raise RuntimeError("Fixed-capacity W4A8 DeepEP HT requires a single ubatch")
        if apply_router_weight_on_input:
            if topk_ids.size(1) != 1:
                raise ValueError("router weighting on input requires topk=1")
            a1 = a1 * topk_weights.to(a1.dtype)

        source_shape = tuple(a1.shape)
        receive_shape = (capacity, a1.size(1))
        device = a1.device
        sender_int8 = self.fixed_sender_int8
        payload = a1
        if sender_int8:
            q, scale = _quantize_ht_rows(a1)
            _check_ht_quantized(q, scale, source_shape, device)
            payload = (q.contiguous(), scale.contiguous())

        # Fixed receive capacity skips the host count read. Let DeepEP place
        # the communication dependency on the caller's stream for buffer reuse.
        per_rank, per_rdma, per_expert, to_rank, layout_event = (
            self.buffer.get_dispatch_layout(
                topk_idx=topk_ids, num_experts=num_experts, async_finish=False,
            )
        )
        received, local_ids, weights, _, handle, event = self.buffer.dispatch(
            x=payload,
            num_tokens_per_rank=per_rank,
            num_tokens_per_rdma_rank=per_rdma,
            is_token_in_rank=to_rank,
            num_tokens_per_expert=per_expert,
            topk_idx=topk_ids,
            topk_weights=topk_weights,
            expert_alignment=1,
            num_worst_tokens=capacity,
            config=self._get_dispatch_config(),
            previous_event=layout_event,
            async_finish=False,
        )
        if handle is None:
            raise RuntimeError("Fixed-capacity DeepEP HT requires a combine handle")
        self.handles[dbo_current_ubatch_id()] = handle

        def receive():
            if event.event is not None:
                event.current_stream_wait()
            if sender_int8:
                if not isinstance(received, tuple) or len(received) != 2:
                    raise RuntimeError("DeepEP HT did not return the INT8 payload and scales")
                x, scale = received
                _check_ht_quantized(x, scale, receive_shape, device)
            else:
                x = received
            shape = (capacity, topk_ids.size(1))
            if (tuple(x.shape) != receive_shape
                    or local_ids is None or tuple(local_ids.shape) != shape
                    or weights is None or tuple(weights.shape) != shape):
                raise RuntimeError("DeepEP HT returned an incompatible fixed receive layout")
            # The fixed path may return no host counts. DeepEP fills the
            # unused route slots with -1. Count only live local routes.
            local_experts = num_experts // self.num_dispatchers()
            counts = count_expert_num_tokens(local_ids, local_experts, None)
            if sender_int8:
                return x, scale, FixedHTInt8ExpertTokens(counts, None), local_ids, weights
            # The owned receive quantizer masks unused payload rows on load.
            return x, None, FixedHTExpertTokens(counts, None), local_ids, weights

        return receive


class HcuCTLLPrepareAndFinalize(DeepEPLLPrepareAndFinalize):
    """Inherit native constructor/finalize; speak the actual HCU INT8 wire ABI."""
    use_int8_dispatch = True

    def __init__(self, *args, reset_before_dispatch=False,
                 preserve_agrs_quantization=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.reset_before_dispatch = reset_before_dispatch
        self.preserve_agrs_quantization = preserve_agrs_quantization

    def prepare_async(self, a1, topk_weights, topk_ids, num_experts, expert_map,
                      apply_router_weight_on_input, quant_config, defer_input_quant=False):
        _check_quant(quant_config)
        if defer_input_quant or self.use_fp8_dispatch or self.use_ue8m0_dispatch:
            raise ValueError('HCU W4A8 LL requires explicit INT8-only dispatch')
        if a1.ndim != 2 or a1.dtype != torch.bfloat16 or a1.shape[1] not in self.SUPPORTED_HIDDEN_SIZES:
            raise ValueError('HCU LL requires an admitted BF16 hidden size')
        if a1.shape[0] > self.max_tokens_per_rank:
            raise ValueError('HCU LL input exceeds checked token capacity')
        if self.preserve_agrs_quantization and (
                num_experts != 128 or a1.shape[1] != 5120
                or self.num_dispatchers() <= 1
                or num_experts % self.num_dispatchers()):
            raise ValueError('W4A8 BF16 wire is reserved for the admitted draft geometry')
        # v0.33 core routers emit int32 topk_ids; the legacy v0.29 plugin
        # path used int64. Accept both, reject anything else.
        if (topk_ids.dtype not in (torch.int32, torch.int64)
                or topk_weights.dtype != torch.float32
                or topk_ids.shape != topk_weights.shape
                or topk_ids.shape[0] != a1.shape[0]):
            raise ValueError('HCU LL routing IDs/weights have incompatible shape or dtype')
        weights = topk_weights
        if apply_router_weight_on_input:
            if topk_ids.shape[1] != 1:
                raise ValueError('router weighting on input requires topk=1')
            a1 = a1 * topk_weights.to(a1.dtype)
            weights = torch.ones_like(topk_weights)
        ids = topk_ids if self.global_to_physical is None else self.global_to_physical[topk_ids]
        if self.reset_before_dispatch:
            # Emit even when the previous Python call used the same layout:
            # graph replay may transition between different captured layouts.
            self.buffer.clean_low_latency_buffer(
                self.max_tokens_per_rank, a1.shape[1], num_experts,
                quant_group_size=0, num_topk=ids.shape[1])
        received, counts, handle, _, hook = self.buffer.low_latency_dispatch(
            a1, ids, weights, self.max_tokens_per_rank, num_experts,
            quant_type=0 if self.preserve_agrs_quantization else 1,
            quant_group_size=0, fp8_round_scale=False,
            async_finish=False, return_recv_hook=True)
        if not callable(hook) or handle is None:
            raise RuntimeError('HCU LL did not return a handle and recv hook')
        expected_e = num_experts // self.num_dispatchers()
        expected_t = self.max_tokens_per_rank * self.num_dispatchers()
        if self.preserve_agrs_quantization:
            if (not isinstance(received, torch.Tensor) or received.dtype != torch.bfloat16
                    or received.device != a1.device
                    or tuple(received.shape) != (expected_e, expected_t, 5120)
                    or counts.dtype != torch.int32 or counts.device != a1.device
                    or tuple(counts.shape) != (expected_e,)):
                raise RuntimeError('HCU draft BF16 receive layout disagrees with EP capacity')
            self.handles[dbo_current_ubatch_id()] = handle
            def receive():
                # The modular kernel calls this only after the native recv
                # hook. Reuse the public AG/RS quantizer and retain device counts.
                from hcu_vllm_das.dspark_ll_quant import quantize_receiver
                q, scale = quantize_receiver(received, counts)
                return q, scale, mk.ExpertTokensMetadata(counts, None), None, None
            return hook, receive
        if not isinstance(received, tuple) or len(received) != 2:
            raise RuntimeError('HCU LL did not return quantized data')
        q, scale = received
        if q.dtype != torch.int8 or tuple(q.shape) != (expected_e, expected_t, a1.shape[1]) or q.device != a1.device:
            raise RuntimeError('HCU LL INT8 receive layout disagrees with EP capacity')
        scale = normalize_batched_scales_shape(scale, expected_e)
        if scale.dtype != torch.float32 or tuple(scale.shape) != (expected_e, expected_t, 1) or scale.device != q.device:
            raise RuntimeError('HCU LL requires FP32 batched per-token scales')
        if counts.dtype != torch.int32 or tuple(counts.shape) != (expected_e,) or counts.device != q.device:
            raise RuntimeError('HCU LL expert counts have incompatible layout')
        self.handles[dbo_current_ubatch_id()] = handle
        return hook, lambda: (q, scale, mk.ExpertTokensMetadata(counts, None), None, None)
