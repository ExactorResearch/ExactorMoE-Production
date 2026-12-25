"""exactor-distill: MoE router distillation into EXACTOR GXOR/ESOP rules.

Pipeline: collect router activations -> binarize to B^64/128 -> synthesize
compact XOR-label rules via `exactor.simplify_esop` (exactor-core-v128
gxOR pipeline) -> prune GGUF expert tensors -> emit packed rule blobs for a
low-latency CPU router runtime.
"""

from .binarizer import ActivationBinarizer, pack_minterms
from .rules_format import PackedRule, pack_rules_blob, unpack_rules_blob

try:
    from .distiller import MoERouterDistiller, temperature_to_min_support
    EXACTOR_AVAILABLE = True
except ImportError:
    MoERouterDistiller = None  # type: ignore[assignment,misc]
    temperature_to_min_support = None  # type: ignore[assignment]
    EXACTOR_AVAILABLE = False

__all__ = [
    "ActivationBinarizer",
    "EXACTOR_AVAILABLE",
    "MoERouterDistiller",
    "PackedRule",
    "pack_minterms",
    "pack_rules_blob",
    "temperature_to_min_support",
    "unpack_rules_blob",
]

__version__ = "0.1.0"
