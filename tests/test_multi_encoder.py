import unittest

from baseline import Encoded
from multi_encoder import direct, pool
from reserve_common import VERTICALS


class MultiEncoderTests(unittest.TestCase):
    def test_pool_and_invalid_source(self):
        self.assertEqual(pool([[0.25], [0.75]]), [0.5])
        self.assertAlmostEqual(pool([[0.8], [0.5]], True)[0], 2 / 3)
        for bad in ([], [float("nan")], [1.01]):
            with self.assertRaises(ValueError):
                pool([[0.5], bad])

    def test_only_calibration_labels_set_thresholds(self):
        def frame(prefix, target):
            return Encoded([dict(chat_id=prefix + v, vertical=v, target=target,
                                 messages=[dict(side=False, text="500 или 900")]) for v in VERTICALS])

        cal = frame("cal", "500")
        for gold in ("NONE", "500", "900"):
            result = direct(cal, frame("ev", gold), [0.8, 0.1] * 4, [0.7, 0.8] * 4)
            self.assertEqual(result["thresholds"], dict.fromkeys(VERTICALS, 0.8))
            self.assertEqual(result["texts"], ["900"] * 4)
