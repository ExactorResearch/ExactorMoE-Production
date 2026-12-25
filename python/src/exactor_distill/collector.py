"""Activation/router collector using PyTorch forward hooks.

Captures hidden states feeding each MoE router plus the top-k expert ids and
gating weights produced by the original router. Works with HuggingFace
models that expose a router/gate module per MoE layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class LayerCapture:
    hidden: list[np.ndarray] = field(default_factory=list)
    topk_ids: list[np.ndarray] = field(default_factory=list)
    topk_weights: list[np.ndarray] = field(default_factory=list)

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        H = np.concatenate(self.hidden, axis=0)
        ids = np.concatenate(self.topk_ids, axis=0)
        w = np.concatenate(self.topk_weights, axis=0)
        return H, ids, w


class MoERouterCollector:
    """Hook-based collector for MoE router inputs/outputs."""

    def __init__(
        self,
        model: Any,
        layer_ids: list[int] | None = None,
        router_attr_candidates: tuple[str, ...] = (
            "mlp.gate",
            "gate",
            "router",
            "mlp.router",
            "experts.gate",
        ),
    ):
        self.model = model
        self.layer_ids = layer_ids
        self.router_attr_candidates = router_attr_candidates
        self.captures: dict[int, LayerCapture] = {}
        self._hooks: list[Any] = []

    def _layers(self):
        for attr in ("model.layers", "transformer.h", "layers", "gpt_neox.layers"):
            cur = self.model
            for part in attr.split("."):
                cur = getattr(cur, part, None)
                if cur is None:
                    break
            if cur is not None:
                return cur
        raise RuntimeError("could not locate transformer layers")

    def _find_router(self, layer_idx: int):
        layer = self._layers()[layer_idx]
        for cand in self.router_attr_candidates:
            mod = layer
            for part in cand.split("."):
                mod = getattr(mod, part, None)
                if mod is None:
                    break
            if mod is not None:
                return mod
        raise RuntimeError(f"no router module found in layer {layer_idx}")

    def attach(self) -> "MoERouterCollector":
        import torch  # local import; torch is optional

        layer_ids = self.layer_ids
        if layer_ids is None:
            layer_ids = []
            for i in range(len(self._layers())):
                try:
                    self._find_router(i)
                    layer_ids.append(i)
                except RuntimeError:
                    continue

        for i in layer_ids:
            router = self._find_router(i)
            cap = LayerCapture()
            self.captures[i] = cap

            def _make_hook(cap=cap):
                def hook(module, args, output):
                    if args:
                        h = args[0]
                        if isinstance(h, (list, tuple)):
                            h = h[0]
                        cap.hidden.append(
                            h.detach().float().cpu().reshape(-1, h.shape[-1]).numpy()
                        )
                    out = output
                    if isinstance(out, (list, tuple)) and len(out) >= 3:
                        # OLMoE-style: (logits, scores, indices)
                        weights, ids = out[1], out[2]
                    elif isinstance(out, (list, tuple)) and len(out) >= 2:
                        weights, ids = out[0], out[1]
                    else:
                        logits = out
                        if hasattr(logits, "detach"):
                            logits = logits.detach().float().cpu()
                        k = getattr(module, "top_k", 2)
                        w, idx = torch.topk(
                            torch.softmax(logits, dim=-1), k, dim=-1
                        )
                        weights, ids = w, idx
                    cap.topk_weights.append(weights.detach().float().cpu().numpy())
                    cap.topk_ids.append(ids.detach().cpu().numpy())

                return hook

            self._hooks.append(router.register_forward_hook(_make_hook()))
        return self

    def detach(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def __enter__(self):
        return self.attach()

    def __exit__(self, *exc):
        self.detach()


__all__ = ["LayerCapture", "MoERouterCollector"]
