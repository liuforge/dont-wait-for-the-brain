"""Turn camera images into data URLs for OpenAI-compatible vision APIs, without hard dependencies.

Accepted images: encoded bytes (PNG/JPEG), a file path, a PIL image, or an HxWx3 / HxW uint8 array (numpy or any
object with ``shape``, ``dtype`` and ``tobytes()``).
"""
from __future__ import annotations

import base64
import io
import struct
import zlib
from pathlib import Path
from typing import Any


def _png(array: Any) -> bytes:
    """Minimal PNG encoder for uint8 RGB or grayscale arrays."""
    shape = tuple(array.shape)
    if len(shape) == 2:
        h, w, color, ch = shape[0], shape[1], 0, 1
    elif len(shape) == 3 and shape[2] in (3, 4):
        h, w, ch = shape
        color = 2 if ch == 3 else 6
    else:
        raise ValueError(f"expected HxW or HxWx3/4 image, got shape {shape}")
    if str(getattr(array, "dtype", "uint8")) != "uint8":
        raise ValueError("expected a uint8 image")
    raw = array.tobytes()
    stride = w * ch
    rows = b"".join(b"\x00" + raw[i * stride:(i + 1) * stride] for i in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, color, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(rows, 6)) + chunk(b"IEND", b"")


def encode(image: Any) -> tuple[bytes, str]:
    """Return (encoded bytes, mime type)."""
    if isinstance(image, (bytes, bytearray)):
        data = bytes(image)
    elif isinstance(image, (str, Path)):
        data = Path(image).read_bytes()
    elif hasattr(image, "save") and hasattr(image, "size"):          # PIL image
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        data = buf.getvalue()
    elif hasattr(image, "shape") and hasattr(image, "tobytes"):
        data = _png(image)
    else:
        raise TypeError(f"unsupported image type {type(image).__name__}")
    mime = "image/png" if data[:8] == b"\x89PNG\r\n\x1a\n" else "image/jpeg"
    return data, mime


def to_data_url(image: Any) -> str:
    data, mime = encode(image)
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


def size(image: Any) -> tuple[int, int] | None:
    """(width, height) if it can be read without decoding, else None."""
    if hasattr(image, "save") and hasattr(image, "size"):
        return tuple(image.size)                                   # type: ignore[return-value]
    if hasattr(image, "shape"):
        return int(image.shape[1]), int(image.shape[0])
    data = image if isinstance(image, (bytes, bytearray)) else None
    if data is not None and data[:8] == b"\x89PNG\r\n\x1a\n":
        return struct.unpack(">II", data[16:24])
    return None
