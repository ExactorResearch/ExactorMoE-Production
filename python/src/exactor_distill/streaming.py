"""Memory-efficient MoE activation collector for low-RAM machines.

Layer-sweep streaming forward: hidden states are checkpointed to a disk
memmap between layers, and each decoder layer's weights are loaded from
safetensors exactly once (~1-2 GB peak RAM). Captures router inputs and
top-k decisions via a hook on `mlp.gate`. Designed for OLMoE
(`OlmoeForCausalLM`); lm_head is never loaded.
"""

from __future__ import annotations

import gc
import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class StreamCapture:
    hidden: list[np.ndarray] = field(default_factory=list)
    topk_ids: list[np.ndarray] = field(default_factory=list)
    topk_weights: list[np.ndarray] = field(default_factory=list)
    # optional direct-to-disk hidden storage (low-RAM mode)
    hidden_memmap: Any = None
    hidden_path: str | None = None
    hidden_rows: int = 0
    _hidden_dim: int = 0

    def init_memmap(self, path: str, total_tokens: int, hidden_dim: int):
        self.hidden_path = path
        self._hidden_dim = hidden_dim
        self.hidden_memmap = np.memmap(
            path, dtype=np.float32, mode="w+", shape=(total_tokens, hidden_dim)
        )

    def write_hidden(self, arr: np.ndarray):
        """Append rows to the memmap (batches arrive in order)."""
        n = arr.shape[0]
        self.hidden_memmap[self.hidden_rows : self.hidden_rows + n] = arr
        self.hidden_rows += n

    def arrays(self):
        return (
            np.concatenate(self.hidden, axis=0),
            np.concatenate(self.topk_ids, axis=0),
            np.concatenate(self.topk_weights, axis=0),
        )

    def arrays_memmap(self, work_dir: str, tag: str = "cap"):
        """Like arrays() but hidden states go to a float32 memmap on disk
        (avoids multi-GB contiguous RAM allocations)."""
        ids = np.concatenate(self.topk_ids, axis=0)
        w = np.concatenate(self.topk_weights, axis=0)
        if self.hidden_memmap is not None:
            n = self.hidden_rows
            H = self.hidden_memmap[:n]
            H.flush()
            return H, ids, w
        n = sum(h.shape[0] for h in self.hidden)
        d = self.hidden[0].shape[1] if self.hidden else 0
        path = os.path.join(work_dir, f"{tag}_hidden.f32")
        H = np.memmap(path, dtype=np.float32, mode="w+", shape=(n, d))
        off = 0
        for h in self.hidden:
            H[off : off + h.shape[0]] = h
            off += h.shape[0]
        H.flush()
        return H, ids, w


def _router_hook(cap: StreamCapture, hidden_offset_fn=None):
    def hook(module, args, output):
        h = args[0]
        if isinstance(h, (list, tuple)):
            h = h[0]
        hnp = h.detach().float().cpu().reshape(-1, h.shape[-1]).numpy()
        if cap.hidden_memmap is not None:
            cap.write_hidden(hnp)
        else:
            cap.hidden.append(hnp)
        out = output
        if isinstance(out, (list, tuple)) and len(out) >= 3:
            _logits, scores, indices = out
        elif isinstance(out, (list, tuple)) and len(out) >= 2:
            scores, indices = out
        else:
            return
        cap.topk_weights.append(scores.detach().float().cpu().numpy())
        cap.topk_ids.append(indices.detach().cpu().numpy())

    return hook


class StreamingMoECollector:
    """Sequential per-layer forward for OLMoE-family models on CPU."""

    def __init__(self, model_dir: str, dtype: str = "float32", work_dir: str | None = None):
        import torch
        from transformers import AutoConfig, AutoTokenizer

        self.model_dir = model_dir
        self.torch = torch
        self.dtype = getattr(torch, dtype)
        self.config = AutoConfig.from_pretrained(model_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.work_dir = work_dir or tempfile.mkdtemp(prefix="exactor_stream_")

        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.exists(idx_path):
            with open(idx_path) as f:
                self.weight_map = json.load(f)["weight_map"]
        else:
            from safetensors import safe_open

            shards = [f for f in os.listdir(model_dir) if f.endswith(".safetensors")]
            self.weight_map = {}
            with safe_open(os.path.join(model_dir, shards[0]), framework="pt") as f:
                for k in f.keys():
                    self.weight_map[k] = shards[0]
        self._shards: dict[str, Any] = {}
        self.captures: dict[int, StreamCapture] = {}
        self._n_layers = self.config.num_hidden_layers

    # safetensors dtype -> (numpy dtype, torch dtype)
    _ST_DTYPE = {
        "F64": ("float64", "float64"), "F32": ("float32", "float32"),
        "F16": ("float16", "float16"), "BF16": ("uint16", "bfloat16"),
        "I64": ("int64", "int64"), "I32": ("int32", "int32"),
        "I16": ("int16", "int16"), "I8": ("int8", "int8"),
        "U8": ("uint8", "uint8"), "BOOL": ("bool", "bool"),
    }
    _shard_headers: dict[str, tuple[int, dict]] = {}

    def _shard_header(self, fname: str):
        """Parse safetensors header once (8-byte len + JSON). No mmap."""
        if fname not in self._shard_headers:
            path = os.path.join(self.model_dir, fname)
            with open(path, "rb") as f:
                hlen = int.from_bytes(f.read(8), "little")
                header = json.loads(f.read(hlen).decode("utf-8"))
                data_base = 8 + hlen
            self._shard_headers[fname] = (data_base, header)
        return self._shard_headers[fname]

    def _read_tensor(self, fname: str, name: str):
        """Read one tensor via plain file I/O (no mmap commit charge)."""
        import numpy as np
        import torch

        data_base, header = self._shard_header(fname)
        info = header[name]
        np_dtype_name, torch_dtype_name = self._ST_DTYPE[info["dtype"]]
        start, end = info["data_offsets"]
        with open(os.path.join(self.model_dir, fname), "rb") as f:
            f.seek(data_base + start)
            buf = f.read(end - start)
        if info["dtype"] == "BF16":
            t = torch.frombuffer(bytearray(buf), dtype=torch.bfloat16)
        else:
            arr = np.frombuffer(buf, dtype=np.dtype(np_dtype_name))
            t = torch.from_numpy(arr.copy())
        t = t.reshape(info["shape"])
        target = getattr(torch, torch_dtype_name)
        return t.to(target) if t.dtype != target else t

    def _get_params(self, names: list[str]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for n in names:
            out[n] = self._read_tensor(self.weight_map[n], n)
        return out

    _EXPERT_KEY_RE = re.compile(
        r"mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight$"
    )

    def _layer_state_dict(self, layer_idx: int) -> dict[str, Any]:
        """Load one decoder layer, fusing per-expert checkpoint tensors.

        OLMoE checkpoints store experts as `mlp.experts.{i}.{gate,up,down}_proj`
        while transformers>=5 `OlmoeExperts` expects fused
        `mlp.experts.gate_up_proj` / `mlp.experts.down_proj` Parameters.
        Expert tensors are fused incrementally to keep peak RAM low.
        """
        import torch as _torch

        prefix = f"model.layers.{layer_idx}."
        names = [n for n in self.weight_map if n.startswith(prefix)]

        expert_names = [n for n in names if self._EXPERT_KEY_RE.match(n[len(prefix):])]
        other_names = [n for n in names if n not in set(expert_names)]

        sd: dict[str, Any] = {}
        for n, t in self._get_params(other_names).items():
            sd[n[len(prefix):]] = t

        if not expert_names:
            return sd

        # group expert keys by index
        by_idx: dict[int, dict[str, str]] = {}
        for n in expert_names:
            rel = n[len(prefix):]
            m = self._EXPERT_KEY_RE.match(rel)
            idx, kind = int(m.group(1)), m.group(2)
            by_idx.setdefault(idx, {})[kind] = n
        n_exp = len(by_idx)

        # read first expert to learn shapes, then preallocate fused params
        first = by_idx[0]
        g0 = self._read_tensor(self.weight_map[first["gate"]], first["gate"])
        u0 = self._read_tensor(self.weight_map[first["up"]], first["up"])
        d0 = self._read_tensor(self.weight_map[first["down"]], first["down"])
        gate_up = _torch.empty(
            (n_exp, g0.shape[0] + u0.shape[0], g0.shape[1]), dtype=self.dtype
        )
        down = _torch.empty((n_exp,) + tuple(d0.shape), dtype=self.dtype)
        gate_up[0] = _torch.cat([g0, u0], dim=0).to(self.dtype)
        down[0] = d0.to(self.dtype)
        del g0, u0, d0

        for i in range(1, n_exp):
            e = by_idx[i]
            g = self._read_tensor(self.weight_map[e["gate"]], e["gate"])
            u = self._read_tensor(self.weight_map[e["up"]], e["up"])
            d = self._read_tensor(self.weight_map[e["down"]], e["down"])
            gate_up[i] = _torch.cat([g, u], dim=0).to(self.dtype)
            down[i] = d.to(self.dtype)
            del g, u, d
        sd["mlp.experts.gate_up_proj"] = gate_up
        sd["mlp.experts.down_proj"] = down
        return sd

    # ------------------------------------------------------------------

    def collect(
        self,
        texts: list[str],
        batch_size: int = 8,
        max_length: int = 256,
        layer_ids: list[int] | None = None,
        progress: bool = True,
        on_layer=None,
    ) -> dict[int, StreamCapture]:
        """If `on_layer(layer_id, capture)` is given, it is invoked right after
        each layer's sweep finishes; the caller may distill and free the
        capture immediately (keeps peak RAM ~one layer)."""
        torch = self.torch
        cfg = self.config
        from transformers.models.olmoe.modeling_olmoe import (
            OlmoeDecoderLayer,
            OlmoeRotaryEmbedding,
        )
        from transformers.masking_utils import create_causal_mask

        wanted = set(layer_ids) if layer_ids is not None else set(range(self._n_layers))
        hidden_size = cfg.hidden_size

        # ---- tokenize everything up front --------------------------------
        batches = []
        for i in range(0, len(texts), batch_size):
            enc = self.tokenizer(
                texts[i : i + batch_size], return_tensors="pt",
                truncation=True, max_length=max_length, padding=True,
            )
            batches.append((enc["input_ids"], enc["attention_mask"]))

        # flat token offsets for the hidden-state memmap
        shapes = [(ids.shape[0], ids.shape[1]) for ids, _ in batches]
        offsets = np.cumsum([0] + [b * s for b, s in shapes])
        total_tokens = int(offsets[-1])
        hidden_path = os.path.join(self.work_dir, "hidden.f32")
        H = np.memmap(hidden_path, dtype=np.float32, mode="w+",
                      shape=(total_tokens, hidden_size))

        # ---- embed all batches into H ------------------------------------
        embed = self._get_params(["model.embed_tokens.weight"])["model.embed_tokens.weight"]
        for bi, (ids, _mask) in enumerate(batches):
            B, S = ids.shape
            emb = torch.nn.functional.embedding(ids, embed)
            H[offsets[bi] : offsets[bi] + B * S] = (
                emb.detach().float().cpu().numpy().reshape(B * S, hidden_size)
            )
            if progress:
                print(f"  embed batch {bi + 1}/{len(batches)}", flush=True)
        del embed
        gc.collect()

        rotary = OlmoeRotaryEmbedding(config=cfg)

        # low-RAM mode: hidden captures go straight to per-layer memmaps
        low_ram = len(texts) * max_length > 20000
        if low_ram:
            for L in wanted:
                cap = self.captures.setdefault(L, StreamCapture())
                cap.init_memmap(
                    os.path.join(self.work_dir, f"cap_L{L}_hidden.f32"),
                    total_tokens, hidden_size,
                )

        # allocate decoder layers directly in bf16 (halves peak RAM)
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(self.dtype)

        # ---- layer sweep --------------------------------------------------
        for L in range(self._n_layers):
            layer = OlmoeDecoderLayer(cfg, L)
            layer.load_state_dict(self._layer_state_dict(L))
            layer = layer.to(self.dtype)
            cap = self.captures.setdefault(L, StreamCapture()) if L in wanted else None
            handle = (
                layer.mlp.gate.register_forward_hook(_router_hook(cap))
                if cap is not None else None
            )
            for bi, (ids, attn) in enumerate(batches):
                B, S = ids.shape
                n_tok = B * S
                sl = slice(offsets[bi], offsets[bi] + n_tok)
                hidden = (
                    torch.from_numpy(np.asarray(H[sl]))
                    .to(self.dtype)
                    .reshape(B, S, hidden_size)
                )
                position_ids = torch.arange(S).unsqueeze(0).expand(B, -1)
                position_embeddings = rotary(hidden, position_ids)
                causal_mask = create_causal_mask(
                    config=cfg,
                    inputs_embeds=hidden,
                    attention_mask=attn,
                    past_key_values=None,
                    position_ids=position_ids,
                )
                with torch.no_grad():
                    hidden = layer(
                        hidden,
                        attention_mask=causal_mask,
                        position_ids=position_ids,
                        position_embeddings=position_embeddings,
                        use_cache=False,
                    )
                H[sl] = hidden.detach().float().cpu().numpy().reshape(n_tok, hidden_size)
                del hidden, causal_mask, position_embeddings
            if handle is not None:
                handle.remove()
            del layer
            gc.collect()
            if progress:
                print(f"  layer {L + 1}/{self._n_layers} done", flush=True)
            if on_layer is not None and L in self.captures:
                on_layer(L, self.captures[L])

        H.flush()
        torch.set_default_dtype(prev_dtype)
        for L in list(self.captures):
            if L not in wanted:
                del self.captures[L]
        return self.captures


__all__ = ["StreamCapture", "StreamingMoECollector"]
