import unittest

from template_neighbors import Encoded, VERTICALS, neighbors


class NeighborsTests(unittest.TestCase):
    def test_only_fit_labels_and_same_vertical(self):
        def frame(prefix, gold):
            return Encoded([dict(group=prefix + v + str(i), chat_id=prefix + v + str(i),
                                 vertical=v, target=gold(v),
                                 messages=[dict(side=False, text="за 500 заберу")])
                            for i in range(2) for v in VERTICALS])

        fit = frame("fit", lambda v: "500" if v == "Services" else "NONE")
        cal = frame("cal", lambda v: "NONE")
        ev = frame("ev", lambda v: "500")
        x, y = neighbors(fit, cal, ev)
        self.assertEqual(x.tolist(), y.tolist())
        for row, values in zip(ev.rows, y, strict=True):
            self.assertEqual(values[2], float(row["vertical"] == "Services"))
        with self.assertRaisesRegex(ValueError, "leakage"):
            neighbors(fit, cal, fit)
