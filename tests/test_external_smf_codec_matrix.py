import unittest

import numpy as np

try:
    from finetuning.run_external_smf_codec_matrix import unwrap, wrap
except ModuleNotFoundError as exc:
    if exc.name != "bitarray":
        raise
    unwrap = None


@unittest.skipIf(unwrap is None, "Optional bitarray wheel not installed")
class ExternalSmfMatrixTests(unittest.TestCase):
    def test_exact_special_bits_and_checksum(self):
        raw = np.array([[0x7f800000, 0xff800000, 0x7fc00008, 0x80000000, 0x3f800000]], "u4").view("f4")

        def encode(padded):
            self.assertTrue(np.isfinite(padded).all())
            self.assertFalse(np.signbit(padded).any())
            return padded.tobytes()

        decoder = lambda data: np.frombuffer(data, "f4").reshape(raw.shape).copy()
        frame, side = wrap(raw, encode)
        self.assertGreater(side, 0)
        np.testing.assert_array_equal(unwrap(frame, decoder).view("u4"), raw.view("u4"))
        with self.assertRaisesRegex(ValueError, "Invalid external SMF frame"):
            unwrap(frame[:-1]+bytes([frame[-1] ^ 1]), decoder)
