"""Report-125 framing of native DASPack Uniform and exact float32 escapes."""
import struct
import zlib

import numpy as np


HEADER = struct.Struct("<4sIII")


def encode(raw, step, coder, uniform):
    if raw.ndim != 2 or raw.dtype != np.float32 or not raw.size:
        raise ValueError("Expected nonempty float32 channel-by-time tile")
    step = float(np.float32(step))
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Invalid DASPack step")
    # Native Rust rounds ties away from zero. Never let large integers enter
    # the reversible i32 wavelet/predictor, or leave special values implicit.
    with np.errstate(invalid="ignore", over="ignore"):
        x = raw.astype(np.float64)
        q = np.copysign(np.floor(np.abs(x / step) + .5), x)
        xf = (q * step).astype(np.float32)
        mask = (~np.isfinite(x) | (np.abs(q) > (1 << 20))
                | (np.abs(xf.astype(np.float64) - x) > step / 2)
                | ((raw == 0) & np.signbit(raw)))
    pos = np.flatnonzero(mask).astype("<u4")
    escapes = np.column_stack((pos, raw.view("u4").ravel()[pos])).astype("<u4")
    side = zlib.compress(escapes.tobytes(), 6) if pos.size else b""
    payload = coder.encode(np.ascontiguousarray(np.where(mask, 0., x)), uniform(step))
    body = HEADER.pack(b"DPF1", len(payload), len(side), pos.size) + payload + side
    return body + struct.pack("<I", zlib.crc32(body)), step, len(payload), len(side)


def decode(frame, coder):
    magic, n, side, count = HEADER.unpack_from(frame)
    end = HEADER.size + n
    if (magic != b"DPF1" or end + side + 4 != len(frame)
            or zlib.crc32(frame[:-4]) != struct.unpack("<I", frame[-4:])[0]
            or bool(side) != bool(count)):
        raise ValueError("Invalid DPF1 framing")
    raw = np.ascontiguousarray(coder.decode(frame[HEADER.size:end]), dtype=np.float32)
    if count:
        escaped = np.frombuffer(zlib.decompress(frame[end:-4]), "<u4").reshape(-1, 2)
        pos = escaped[:, 0]
        if count != len(pos) or pos[-1] >= raw.size or np.any(pos[1:] <= pos[:-1]):
            raise ValueError("Invalid exact escape indices")
        raw.view("u4").ravel()[pos] = escaped[:, 1]
    return raw
