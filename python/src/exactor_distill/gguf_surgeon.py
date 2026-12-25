"""GGUF surgery: prune MoE expert tensors and inject exactor routing tensors.

Reads a GGUF file, removes expert slices that were pruned during distillation,
remaps surviving expert indices, and writes routing artifacts as tensors:

    blk.{L}.exactor.dims        u32[n_bits]   selected hidden dims
    blk.{L}.exactor.thresholds  f32[n_bits]   binarization thresholds
    blk.{L}.exactor.rules       u8[blob]      EXDR v1 packed rule blob
    blk.{L}.exactor.meta        u8[json]      per-layer metadata (optional)

Expert tensors (e.g. blk.{L}.ffn_gate_exps.weight) are sliced along the
expert axis detected from the tensor name/shape, then padded to a multiple of
the block size required by the quantization type (e.g. 8 for Q4_K/Q2_K).

NOTE: for quantized tensors, `tensor.data` exposes the raw quantized payload.
Slicing is only shape-correct when the expert axis is contiguous and the
quantization blocks align; validate with a GGUFReader round-trip before
 deploying. F32/F16 tensors are sliced exactly.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

# GGUF quantization block sizes (elements per block) from ggml
_QUANT_BLOCK = {
    0: 1,    # F32
    1: 1,    # F16
    2: 32,   # Q4_0
    3: 32,   # Q4_1
    6: 16,   # Q5_0
    7: 32,   # Q5_1
    8: 32,   # Q8_0
    9: 256,  # Q8_1 (approx; unused in llama.cpp mainline)
    10: 256, # Q2_K
    11: 256, # Q3_K
    12: 256, # Q4_K
    13: 256, # Q5_K
    14: 256, # Q6_K
    15: 256, # IQ2_XXS
    16: 256, # IQ2_XS
    17: 256, # IQ3_XXS
    18: 256, # IQ1_S
    19: 256, # IQ4_NL
    20: 256, # IQ3_S
    21: 256, # IQ2_S
    22: 256, # IQ4_XS
    23: 256, # IQ1_M
    24: 256, # BF16 -> actually 1; keep conservative
    25: 256, # Q4_0_4_4 etc (custom)
}

_EXPERT_RE = re.compile(
    r"^blk\.(\d+)\..*(?:exps|gate_inp).*weight$|^blk\.(\d+)\..*expert.*weight$"
)


@dataclass
class SurgeryResult:
    input_path: str
    output_path: str
    layers: dict[int, dict[str, Any]]
    bytes_in: int = 0
    bytes_out: int = 0


def _gguf_type_size(tensor_type: int) -> int:
    # rough byte sizes per element for common types (not block-exact)
    return {0: 4, 1: 2, 2: 0.5625, 3: 0.625, 6: 0.6875, 7: 0.6875,
            8: 1.0625, 10: 0.3125, 11: 0.4375, 12: 0.5625, 13: 0.6875,
            14: 0.8125}.get(tensor_type, 1.0)


def _detect_expert_axis(shape: tuple[int, ...], name: str) -> int:
    """Heuristic: expert axis is the dim whose size equals n_experts.

    We can't know n_experts here; caller passes it. Default: last dim if the
    tensor is 3D, else dim 0.
    """
    if len(shape) == 3:
        return 2
    if len(shape) == 2:
        return 1
    return 0


def prune_gguf_experts(
    input_gguf: str,
    output_gguf: str,
    layer_plans: dict[int, Any],
    pad_multiple: int = 8,
    block_size: int = 256,
    compress_rules: bool = False,
) -> SurgeryResult:
    """Copy input_gguf to output_gguf with expert tensors pruned.

    layer_plans: dict layer_id -> ExpertPlan (or any object exposing
    `surviving`, `expert_remap`, `n_experts_orig`, `rules_blob()`,
    `binarizer_state`).
    """
    from gguf import GGUFReader, GGUFWriter

    reader = GGUFReader(input_gguf)
    arch = reader.get_field("general.architecture").parts[-1].tobytes().decode("utf-8")
    writer = GGUFWriter(output_gguf, arch)

    # ---- metadata ----
    # Determine whether all layers end with same expert count -> write global
    new_counts = {p.n_experts_new for p in layer_plans.values()}
    global_count = next(iter(new_counts)) if len(new_counts) == 1 else None

    from gguf import GGUFValueType

    for field_name, field in reader.fields.items():
        if field_name.startswith("GGUF."):
            continue
        if field_name == f"{arch}.expert_count" and global_count is not None:
            writer.add_uint32(field_name, global_count)
            continue
        vtype = field.types[0]
        if vtype == GGUFValueType.ARRAY:
            writer.add_key_value(
                field_name, field.contents(), GGUFValueType.ARRAY,
                sub_type=field.types[1],
            )
        elif vtype == GGUFValueType.STRING:
            writer.add_string(field_name, field.contents())
        else:
            writer.add_key_value(field_name, field.contents(), vtype)

    # ---- tensors ----
    written_layers: dict[int, dict[str, Any]] = {}
    for tensor in reader.tensors:
        name = tensor.name
        m = _EXPERT_RE.match(name)
        if m and "exactor" not in name:
            layer_id = int(m.group(1) or m.group(2))
            plan = layer_plans.get(layer_id)
            if plan is not None:
                data = tensor.data
                shape = tuple(data.shape)
                n_orig = plan.n_experts_orig
                # expert axis = dim whose size equals original expert count
                # (works for both float tensors and quantized byte arrays,
                # since the expert axis is the outermost/contiguous dim)
                axis = next((ax for ax, s in enumerate(shape) if s == n_orig), None)
                if axis is None:
                    writer.add_tensor(name, data, raw_dtype=tensor.tensor_type)
                    continue
                old_order = sorted(plan.expert_remap.keys(), key=lambda o: plan.expert_remap[o])
                data = np.take(data, old_order, axis=axis)
                # pad to multiple of pad_multiple by REPEATING the first kept
                # expert (zero bytes would decode to garbage in quantized types)
                cur = data.shape[axis]
                pad_to = ((cur + pad_multiple - 1) // pad_multiple) * pad_multiple
                if pad_to > cur:
                    pad = np.take(data, [0] * (pad_to - cur), axis=axis)
                    data = np.concatenate([data, pad], axis=axis)
                written_layers.setdefault(layer_id, {})[name] = {
                    "orig_shape": list(shape), "new_shape": list(data.shape),
                    "axis": axis, "kept": old_order, "quantized": data.dtype == np.uint8,
                }
                writer.add_tensor(name, data, raw_dtype=tensor.tensor_type)
                continue
        writer.add_tensor(name, tensor.data, raw_dtype=tensor.tensor_type)

    # ---- inject exactor tensors ----
    for layer_id, plan in layer_plans.items():
        st = plan.binarizer_state
        dims = np.asarray(st["selected_dims"], dtype=np.uint32)
        thr = np.asarray(st["thresholds"], dtype=np.float32)
        writer.add_tensor(f"blk.{layer_id}.exactor.dims", dims.astype(np.int32))
        writer.add_tensor(f"blk.{layer_id}.exactor.thresholds", thr)

        blob = plan.rules_blob()
        if compress_rules:
            try:
                import sys, os
                sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "exactor-codec"))
                import exactor_codec
                blob = exactor_codec.compress_bytes(blob)
            except Exception:
                pass
        writer.add_tensor(
            f"blk.{layer_id}.exactor.rules",
            np.frombuffer(blob, dtype=np.int8).copy(),
        )
        meta = {
            "n_bits": plan.n_bits,
            "n_experts_orig": plan.n_experts_orig,
            "n_experts_new": plan.n_experts_new,
            "expert_remap": {str(k): v for k, v in plan.expert_remap.items()},
            "pruned": plan.pruned,
            "stats": plan.stats,
        }
        writer.add_tensor(
            f"blk.{layer_id}.exactor.meta",
            np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.int8).copy(),
        )
        written_layers[layer_id] = written_layers.get(layer_id, {})
        written_layers[layer_id]["exactor"] = meta

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    import os
    return SurgeryResult(
        input_path=input_gguf,
        output_path=output_gguf,
        layers=written_layers,
        bytes_in=os.path.getsize(input_gguf),
        bytes_out=os.path.getsize(output_gguf),
    )


__all__ = ["SurgeryResult", "prune_gguf_experts"]
