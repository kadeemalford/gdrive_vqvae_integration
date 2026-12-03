import unittest
from unittest.mock import patch

import numpy as np

try:
    from compression import orcas_bounded_overlay as overlay
except ModuleNotFoundError as exc:
    if exc.name != "bitarray":
        raise
    overlay = None


@unittest.skipIf(overlay is None, "Optional bitarray wheel not installed")
class OrcasBoundedOverlayTests(unittest.TestCase):
    def test_sparse_restoration_and_cost(self):
        base = np.array([[0, 1, 2, 3], [1, 2, 3, 4]], "f4")
        means = np.array([3, -1], "f4")
        target = base + means[:, None]
        target[0] += np.array([.25, .125, 0, -.5], "f4")
        target[1, 1] += .75
        with patch.object(overlay.codec, "decode", return_value=base):
            frame, cost = overlay.encode(b"fixture", means, target, None, .125)
            y = overlay.decode(frame, None)
            self.assertEqual(cost["escapes"], 3)
            self.assertEqual(sum(v for k, v in cost.items() if k.endswith("_bytes")), len(frame))
            self.assertEqual(np.abs(y-target).max(), .125)
            broken = frame[:16] + bytes([frame[16] ^ 1]) + frame[17:]
            with self.assertRaisesRegex(ValueError, "checksum"):
                overlay.decode(broken, None)

    def test_no_escape_or_all_escapes(self):
        means = np.array([0.], "f4")
        base = np.zeros((1, 6), "f4")
        with patch.object(overlay.codec, "decode", return_value=base):
            for n, raw in ((0, base), (base.size, base+1)):
                frame, cost = overlay.encode(b"x", means, raw, None, .125)
                self.assertEqual(cost["escapes"], n)
                np.testing.assert_array_equal(overlay.decode(frame, None), raw)
