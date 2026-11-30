# SPDX-License-Identifier: Apache-2.0
"""Packed AG/RS for the fixed PCP4 W4A8 target; native HT for other calls."""
import torch
from vllm.distributed import get_ep_group
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.utils import count_expert_num_tokens
from vllm.v1.worker.ubatching import dbo_enabled

from .ct_w4a8_prepare import (
    FixedHTInt8ExpertTokens,
    HcuCTHTPrepareAndFinalize,
    _check_ht_quantized,
    _check_quant,
    _fixed_ht_batch_capacity,
    _quantize_ht_rows,
)

logger = init_logger(f"vllm.{__name__}")
KEY = "hcu_dsv41_fixed_ht_packed_agrs"


class PackedAGRSTokens(FixedHTInt8ExpertTokens):
    def __init__(self, counts, routed_token_bound):
        super().__init__(counts, None)
        self.routed_token_bound = routed_token_bound


class PackedPCPAGRS(HcuCTHTPrepareAndFinalize):
    def __init__(self, native, moe):
        super().__init__(native.buffer, native.num_dispatchers(), native.dp_size,
                         native.rank_expert_offset,
                         fixed_receive_tokens=native.fixed_receive_tokens,
                         fixed_sender_int8=native.fixed_sender_int8)
        self.group = get_ep_group()
        if (self.group.world_size != 4
                or self.group.rank_in_group != self.buffer.rank):
            raise ValueError("Packed AG/RS requires the same four-rank EP ordering")
        pynccl = getattr(self.group.device_communicator, "pynccl_comm", None)
        if pynccl is None or pynccl.disabled or not pynccl.available:
            raise ValueError("Packed AG/RS requires the initialized EP NCCL communicator")
        self._num_experts = moe.num_experts
        self._source_rows = None
        self._comm_stream = torch.cuda.Stream()
        self._input_ready = torch.cuda.Event()
        self._output_ready = torch.cuda.Event()
        logger.info_once("Packed PCP4 MoE AG/RS selected for fixed target batches")

    def prepare_async(self, a1, topk_weights, topk_ids, num_experts, expert_map,
                      apply_router_weight_on_input, quant_config, defer_input_quant=False):
        if self._source_rows is not None:
            raise RuntimeError("Packed AG/RS output was not consumed")
        capacity = _fixed_ht_batch_capacity.get()
        if capacity is None or apply_router_weight_on_input:
            return super().prepare_async(a1, topk_weights, topk_ids, num_experts,
                expert_map, apply_router_weight_on_input, quant_config, defer_input_quant)
        if dbo_enabled() or defer_input_quant:
            raise ValueError("Packed AG/RS requires a single quantized ubatch")
        _check_quant(quant_config)
        rows, hidden = a1.shape
        topk = topk_ids.shape[1]
        if (hidden != 5120 or not 1 <= topk <= 8
                or num_experts != self._num_experts or num_experts % 4
                or topk_ids.shape != topk_weights.shape
                or topk_ids.shape[0] != rows):
            raise ValueError("Packed AG/RS input geometry differs from the fixed target")
        q, scale = _quantize_ht_rows(a1)
        _check_ht_quantized(q, scale, tuple(a1.shape), a1.device)
        ids = topk_ids.to(torch.int64).contiguous()
        weights = topk_weights.to(torch.float32).contiguous()
        id_end = hidden + 8 * topk
        weight_end = id_end + 4 * topk
        scale_end = weight_end + 4
        width = (scale_end + 127) // 128 * 128
        padding = torch.zeros((rows, width - scale_end), dtype=torch.int8, device=a1.device)
        packet = torch.cat((q.contiguous(), ids.view(torch.int8),
                            weights.view(torch.int8), scale.contiguous().view(torch.int8),
                            padding), dim=1)
        # PCP gives every rank the same padded local extent. Packet fields are
        # bitwise payloads; no numeric conversion is performed by the collective.
        gathered = self.group.all_gather(packet, dim=0)
        if gathered.shape != (rows * 4, width):
            raise RuntimeError("Packed AG/RS collective returned an incompatible extent")
        recv_q = gathered[:, :hidden]
        physical = gathered[:, hidden:id_end].view(torch.int64)
        recv_weights = gathered[:, id_end:weight_end].view(torch.float32).contiguous()
        recv_scale = gathered[:, weight_end:scale_end].view(torch.float32)
        local_experts = num_experts // 4
        offset = self.rank_expert_offset
        if offset != self.group.rank_in_group * local_experts:
            raise RuntimeError("Packed AG/RS physical expert partition changed")
        local_ids = torch.where((physical >= offset) & (physical < offset + local_experts),
                                physical - offset, -1)
        counts = count_expert_num_tokens(local_ids, local_experts, None)
        bound = min(int(capacity), rows * 4)
        if bound <= 0:
            raise RuntimeError("Packed AG/RS requires a positive global routing bound")
        metadata = PackedAGRSTokens(counts, bound)
        self._source_rows = rows
        logger.info_once("Packed PCP4 MoE payload active: local_rows=%d bytes_per_row=%d",
                         rows, width)
        return lambda: (recv_q, recv_scale, metadata, local_ids, recv_weights)

    def _finalize(self, output, fused_expert_output, topk_weights, topk_ids,
                  apply_router_weight_on_input, weight_and_reduce_impl, do_async):
        rows = self._source_rows
        if rows is None:
            return super()._finalize(output, fused_expert_output, topk_weights, topk_ids,
                apply_router_weight_on_input, weight_and_reduce_impl, do_async)
        self._source_rows = None
        if (dbo_enabled() or fused_expert_output.dtype != torch.bfloat16
                or fused_expert_output.shape != (4 * rows, output.shape[1])
                or output.shape[0] != rows):
            raise RuntimeError("Packed AG/RS expert output does not match its source rows")
        main = torch.cuda.current_stream()
        self._input_ready.record(main)
        with torch.cuda.stream(self._comm_stream):
            self._comm_stream.wait_event(self._input_ready)
            combined = self.group.reduce_scatter(fused_expert_output, dim=0)
            self._output_ready.record(self._comm_stream)
        fused_expert_output.record_stream(self._comm_stream)
        if combined.shape != output.shape:
            raise RuntimeError("Packed AG/RS reduce-scatter output shape changed")

        def receive():
            current = torch.cuda.current_stream()
            current.wait_event(self._output_ready)
            combined.record_stream(current)
            output.copy_(combined, non_blocking=True)

        if do_async:
            return receive
        receive()
        return None


def select_prepare(native, config, moe):
    extra = (config.additional_config or {}) if config is not None else {}
    requested = extra.get(KEY, False)
    if type(requested) is not bool:
        raise ValueError(f"{KEY} must be boolean")
    if not requested or native.fixed_receive_tokens is None:
        return native
    p = config.parallel_config
    if (not native.fixed_sender_int8 or native.num_dispatchers() != 4
            or config.model_config.quantization != "hcu_dsv41_ct_w4a8"
            or config.model_config.dtype != torch.bfloat16
            or not config.model_config.enforce_eager
            or (p.tensor_parallel_size, p.pipeline_parallel_size,
                p.prefill_context_parallel_size, p.decode_context_parallel_size,
                p.data_parallel_size) != (1, 1, 4, 1, 1)
            or p.enable_dbo or p.use_ubatching or p.enable_eplb
            or config.lora_config is not None or moe.hidden_dim != 5120):
        raise ValueError("Packed AG/RS requires the owned fixed PCP4 W4A8 target")
    return PackedPCPAGRS(native, moe)
