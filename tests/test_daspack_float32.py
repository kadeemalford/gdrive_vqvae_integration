import unittest

import numpy as np

from compression.daspack_float32 import decode, encode


class FixtureCoder:
    def encode(self, raw, step):
        q = np.copysign(np.floor(np.abs(raw / step) + .5), raw)
        return (q * step).astype("<f8").tobytes()

    def decode(self, raw):
        return np.frombuffer(raw, "<f8").reshape(1, -1)


class DaspackFramingTests(unittest.TestCase):
    def test_roundtrip_preserves_special_bits_and_bounds_rounding(self):
        x = np.array([[0.3, -0.25, 0., -0., np.inf, -np.inf, 1e30, np.nan]], "f4")
        x.view("u4")[0, -1] = 0x7fc00125
        coder = FixtureCoder()
        frame, step, _, side = encode(x, .5, coder, float)
        y = decode(frame, coder)
        self.assertGreater(side, 0)
        np.testing.assert_array_equal(x.view("u4")[:, 2:], y.view("u4")[:, 2:])
        self.assertLessEqual(np.max(np.abs(x[:, :2] - y[:, :2])), step/2)

    def test_tampered_frame_rejected(self):
        coder = FixtureCoder()
        frame, *_ = encode(np.zeros((1, 3), "f4"), 1., coder, float)
        altered = frame[:-5] + bytes([frame[-5] ^ 1]) + frame[-4:]
        with self.assertRaisesRegex(ValueError, "framing"):
            decode(altered, coder)
