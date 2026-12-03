import unittest

import numpy as np

try:
    from compression import orcas_full_coverage as codec
except ModuleNotFoundError as exc:
    if exc.name != "bitarray":
        raise
    codec = None


@unittest.skipIf(codec is None, "Optional bitarray wheel not installed")
class OrcasWireTests(unittest.TestCase):
    def test_pack_preserves_non_multiple_edges(self):
        raw = np.arange(1, 18*67+1).reshape(18, 67)
        patches = codec.pack_patches(raw)
        self.assertEqual(patches.shape, (4, 1024))
        self.assertEqual(np.count_nonzero(patches), raw.size)
        np.testing.assert_array_equal(codec.unpack_patches(patches, *raw.shape), raw)

    def test_replay_empty_single_and_multi_symbol(self):
        shape = 2, 65
        scales = np.array([.125, 16384], dtype="f4")
        for count, vocabulary in ((0, 1), (997, 1), (1999, 20)):
            with self.subTest(count=count):
                support = (np.arange(2048) < count).reshape(2, 1024)
                symbols = (np.arange(count) % vocabulary).astype("u1")
                frame, parts = codec.encode(shape, scales, support, symbols)
                self.assertEqual(sum(parts.values()), len(frame))
                s, scale, mask, q = codec.parse(frame)
                self.assertEqual(s, shape)
                np.testing.assert_array_equal(scales.view("u4"), scale.view("u4"))
                np.testing.assert_array_equal(support, mask)
                np.testing.assert_array_equal(symbols, q)
                with self.assertRaisesRegex(ValueError, "checksum"):
                    codec.parse(frame[:-1] + bytes([frame[-1] ^ 1]))

    def test_input_does_not_silently_drop_nonfinite(self):
        x = np.array([[np.inf]], dtype="f4")
        with self.assertRaisesRegex(ValueError, "finite float32"):
            codec.project(x, None)
