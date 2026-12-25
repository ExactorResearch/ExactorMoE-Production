"""Optional exactor-codec integration for rule-blob compression.

Wraps `exactor-codec/exactor_codec.py` (EXAC v1: Golomb-Rice + rANS) so rule
blobs can be stored compressed inside the GGUF as
`blk.{L}.exactor.rules.exac`. Decompression happens at model load time.
"""

from __future__ import annotations

import os
import sys

_CODEC_DIR = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "exactor-codec"
)


def _load_codec():
    if _CODEC_DIR not in sys.path:
        sys.path.insert(0, os.path.abspath(_CODEC_DIR))
    try:
        import exactor_codec  # type: ignore
        return exactor_codec
    except ImportError as e:
        raise ImportError(
            "exactor-codec not found; expected at " + os.path.abspath(_CODEC_DIR)
        ) from e


def compress_blob(data: bytes) -> bytes:
    codec = _load_codec()
    return codec.compress_bytes(data)


def decompress_blob(blob: bytes) -> bytes:
    codec = _load_codec()
    return codec.decompress_bytes(blob)


__all__ = ["compress_blob", "decompress_blob"]
