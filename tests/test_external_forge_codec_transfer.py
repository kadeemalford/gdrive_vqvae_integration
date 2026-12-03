from pathlib import Path
import tempfile
import unittest

import numpy as np

try:
    from finetuning.run_external_forge_codec_transfer import dominate, persist
except ModuleNotFoundError as exc:
    if exc.name != "bitarray":
        raise
    dominate = None


@unittest.skipIf(dominate is None, "Optional bitarray wheel not installed")
class ExternalForgeTransferTests(unittest.TestCase):
    def test_dominance_requires_same_points_at_all_four_events(self):
        rows = []
        for stage in ("8", "9"):
            for well in ("a", "b"):
                rows.extend([
                    dict(stage=stage, well=well, point="orc1_32", cost=10, nrmse=.5),
                    dict(stage=stage, well=well, point="daspack_2", cost=11, nrmse=.6),
                ])
        self.assertEqual(dominate(rows, "cost"), [["orc1_32", "daspack_2"]])
        rows[-1]["nrmse"] = .5
        self.assertEqual(dominate(rows, "cost"), [])

    def test_event_framing_replays_tiles_in_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"event.bin"
            result = persist(path, [b"\x01\x02", b"\x03", b"\x04\x05"],
                             lambda data: np.frombuffer(data, "u1").reshape(1, -1))
            np.testing.assert_array_equal(result, [[1, 2, 3, 4, 5]])
            self.assertEqual(path.stat().st_size, 21)
