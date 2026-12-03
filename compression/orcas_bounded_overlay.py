"""OBE1: exact sparse corrections on centered ORC1 with an absolute error cap."""
import struct
import zlib

import numpy as np

from compression import orcas_full_coverage as codec

HEADER = struct.Struct("<4sIII")
CRC = struct.Struct("<I")


def encode(frame, means, target, model, epsilon):
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Expected a positive finite bound")
    means = np.asarray(means, dtype="<f4")
    prediction = codec.decode(frame, model) + means[:, None]
    if target.dtype != np.float32 or target.shape != prediction.shape or not np.isfinite(target).all():
        raise ValueError("Expected a matching finite float32 target")
    error = np.abs(prediction.astype("f8")-target)
    positions = np.flatnonzero((error > epsilon) | ~np.isfinite(prediction)).astype("<u4")
    words = np.ascontiguousarray(target).view("u4").ravel()
    entries = np.column_stack((positions, words[positions])).astype("<u4", copy=False)
    corrections = zlib.compress(entries.tobytes(), 6) if positions.size else b""
    body = HEADER.pack(b"OBE1", len(frame), len(means), len(positions)) + means.tobytes() + frame + corrections
    payload = body + CRC.pack(zlib.crc32(body))
    return payload, dict(base_bytes=len(frame), mean_bytes=4*len(means), escapes=len(positions),
                         escape_bytes=len(corrections), framing_bytes=HEADER.size+CRC.size)


def decode(payload, model):
    if len(payload) < HEADER.size+CRC.size or zlib.crc32(payload[:-4]) != CRC.unpack_from(payload, len(payload)-4)[0]:
        raise ValueError("Invalid OBE1 checksum")
    magic, length, channels, count = HEADER.unpack_from(payload)
    start = HEADER.size+4*channels
    end = start+length
    side = payload[end:-4]
    if magic != b"OBE1" or channels == 0 or length == 0 or end > len(payload)-4 or bool(side) != bool(count):
        raise ValueError("Invalid OBE1 frame")
    means = np.frombuffer(payload, "<f4", channels, HEADER.size)
    y = codec.decode(payload[start:end], model)
    if y.shape[0] != channels or count > y.size or not np.isfinite(means).all():
        raise ValueError("Invalid OBE1 channels or escapes")
    restored = np.ascontiguousarray(y + means[:, None])
    if count:
        stream = zlib.decompressobj()
        data = stream.decompress(side, 8*count+1)
        if len(data) != 8*count or not stream.eof or stream.unused_data:
            raise ValueError("Invalid OBE1 escape payload")
        pos, words = np.frombuffer(data, "<u4").reshape(-1, 2).T
        if pos[-1] >= restored.size or np.any(pos[1:] <= pos[:-1]):
            raise ValueError("Invalid OBE1 escape positions")
        restored.view("u4").ravel()[pos] = words
    if not np.isfinite(restored).all():
        raise ValueError("Nonfinite OBE1 reconstruction")
    return restored
