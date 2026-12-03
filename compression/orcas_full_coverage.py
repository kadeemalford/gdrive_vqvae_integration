"""ORC1: ORCAS transform/quantizer with full-coverage framing."""
from pathlib import Path
import hashlib
import pickle
import struct
import zlib

import numpy as np
import torch
from bitarray import bitarray
from bitarray.util import canonical_decode, canonical_huffman, sc_decode, sc_encode


ASSETS = {
    "das_dictionary_osc.npy": "cbd9a2000cfcba50a8afe3a16ad42d3399bbc190483f3bf6a9ccb7fbd7b5d2e4",
    "quantization_data.pkl": "cdfb084985c933cdb7b3aefc269139be7bbabcbcc12920799abe51db046a0efc",
}
TIME, SPACE = 64, 16
Q = 20
HEADER = struct.Struct("<4sIIIIB")
CRC = struct.Struct("<I")


def load_model(directory):
    directory = Path(directory)
    for name, digest in ASSETS.items():
        if hashlib.sha256((directory/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Wrong published ORCAS asset: {name}")
    with (directory/"quantization_data.pkl").open("rb") as f:
        # Only the byte-for-byte pinned upstream artifact reaches this loader.
        quantization = pickle.load(f)
    return (np.load(directory/"das_dictionary_osc.npy", allow_pickle=False),
            quantization["levels"], quantization["boundaries"])


def padded_shape(channels, samples):
    return (-(-channels // SPACE) * SPACE, -(-samples // TIME) * TIME)


def pack_patches(raw):
    channels, samples = raw.shape
    c, t = padded_shape(channels, samples)
    padded = np.zeros((t, c), dtype=raw.dtype)
    padded[:samples, :channels] = raw.T
    return padded.reshape(t//TIME, TIME, c//SPACE, SPACE).transpose(0, 2, 1, 3).reshape(-1, TIME*SPACE)


def unpack_patches(patches, channels, samples):
    c, t = padded_shape(channels, samples)
    return patches.reshape(t//TIME, c//SPACE, TIME, SPACE).transpose(0, 2, 1, 3).reshape(t, c)[:samples, :channels].T


def project(raw, dictionary):
    if raw.ndim != 2 or not all(raw.shape) or raw.dtype != np.float32 or not np.isfinite(raw).all():
        raise ValueError("ORC1 requires a nonempty finite float32 channel-time tile")
    scales = np.max(np.abs(raw), axis=1).astype("<f4")
    normalized = np.divide(raw, scales[:, None], out=np.zeros_like(raw), where=scales[:, None] != 0)
    values = torch.from_numpy(pack_patches(normalized)) @ torch.from_numpy(dictionary)
    return scales, values


def quantize(values, k, boundaries):
    if not 1 <= k <= TIME*SPACE:
        raise ValueError("Invalid ORCAS coefficient budget")
    if k < TIME*SPACE:
        indices = torch.topk(values.abs(), k, dim=1).indices
        keep = torch.zeros_like(values, dtype=torch.bool).scatter_(1, indices, True)
        values = torch.where(keep, values, 0)
    values = values.numpy()
    support = values != 0
    selected = values[support]
    symbols = np.digitize(selected, boundaries).astype("u1")
    # Terminal bins are not necessarily overload; measure beyond published levels separately.
    return support, symbols, selected


def encode(shape, scales, support, symbols):
    channels, samples = shape
    c, t = padded_shape(channels, samples)
    if scales.shape != (channels,) or support.size != c*t or np.count_nonzero(support) != len(symbols):
        raise ValueError("Inconsistent ORC1 source geometry")
    mask = bitarray(endian="big")
    mask.pack(support.astype("u1").tobytes())
    mask_wire = sc_encode(mask)
    freq = np.bincount(symbols, minlength=Q)
    alphabet = np.flatnonzero(freq).tolist()
    bits = bitarray(endian="big")
    if len(alphabet) <= 1:
        table = bytes(alphabet)
    else:
        codes, _, order = canonical_huffman({i: int(freq[i]) for i in alphabet})
        table = bytes(v for i in order for v in (i, len(codes[i])))
        bits.encode(codes, symbols)
    body = (HEADER.pack(b"ORC1", channels, samples, len(mask_wire), len(bits), len(alphabet))
            + scales.astype("<f4").tobytes() + table + mask_wire + bits.tobytes())
    return body + CRC.pack(zlib.crc32(body)), {
        "scale_bytes": 4*channels, "support_bytes": len(mask_wire),
        "table_bytes": len(table), "symbol_bytes": len(bits.tobytes()),
        "header_crc_bytes": HEADER.size+CRC.size,
    }


def parse(frame):
    if len(frame) < HEADER.size + CRC.size or zlib.crc32(frame[:-4]) != CRC.unpack_from(frame, len(frame)-4)[0]:
        raise ValueError("Invalid ORC1 checksum")
    magic, channels, samples, mask_bytes, nbits, cardinality = HEADER.unpack_from(frame)
    ntable = cardinality if cardinality <= 1 else 2*cardinality
    offset = HEADER.size + 4*channels
    end = offset + ntable + mask_bytes
    if (magic != b"ORC1" or not channels or not samples or cardinality > Q
            or end + (nbits+7)//8 + CRC.size != len(frame)):
        raise ValueError("Invalid ORC1 header")
    scales = np.frombuffer(frame, "<f4", channels, HEADER.size)
    if not np.isfinite(scales).all() or (scales < 0).any():
        raise ValueError("Invalid ORC1 scale")
    table = frame[offset:offset+ntable]
    mask = sc_decode(frame[offset+ntable:end])
    c, t = padded_shape(channels, samples)
    if len(mask) != c*t:
        raise ValueError("Invalid ORC1 support shape")
    count = mask.count()
    if cardinality <= 1:
        if nbits or bool(count) != bool(cardinality) or (table and table[0] >= Q):
            raise ValueError("Invalid ORC1 constant mode")
        symbols = np.full(count, table[0] if table else 0, dtype="u1")
    else:
        order, lengths = list(table[::2]), list(table[1::2])
        if (len(set(order)) != cardinality or max(order) >= Q or not nbits
                or lengths != sorted(lengths) or not 1 <= min(lengths) <= max(lengths) < Q
                or sum(1 << (Q-n) for n in lengths) != 1 << Q):
            raise ValueError("Invalid ORC1 Huffman table")
        bits = bitarray(endian="big")
        bits.frombytes(frame[end:-4])
        symbols = np.fromiter(canonical_decode(bits[:nbits], np.bincount(lengths).tolist(), order), dtype="u1")
        if len(symbols) != count:
            raise ValueError("Invalid ORC1 symbol count")
    support = np.frombuffer(mask.unpack(), "u1").view(bool).reshape(-1, SPACE*TIME)
    return (channels, samples), scales, support, symbols


def reconstruct(shape, scales, support, symbols, model):
    dictionary, levels, _ = model
    values = np.zeros(support.shape, dtype="f8")
    values[support] = levels[symbols]
    normalized = unpack_patches(values @ dictionary.T, *shape)
    return (normalized * scales[:, None]).astype("f4")


def decode(frame, model):
    return reconstruct(*parse(frame), model)
