import unittest
from types import SimpleNamespace

from expected_f1 import expected_cutoff
from service_verify import blend, replay_batches


class ServiceTests(unittest.TestCase):
    def test_replay_preserves_original_padding_groups(self):
        batches = list(replay_batches([9, 3, 0, 8], 10, "cuda"))
        self.assertEqual(batches, [[0, 1, 2, 3], [8, 9]])
        self.assertEqual(list(replay_batches([9, 3, 0, 8], 10, "cpu")), [[9, 3, 0, 8]])

    def test_tied_confidences_move_together(self):
        rows = [dict(target=t, text=x, vertical="Services") for t, x in
                [("500", "500"), ("NONE", "200"), ("NONE", "300"), ("NONE", "NONE")]]
        for confidence, expected in ((0.45, 0.9), (0.5, 0.5)):
            cut = expected_cutoff(rows, [0.9, confidence, confidence, 1.0])
            self.assertEqual(cut["Services"], expected)

    def test_only_selected_service_occurrence_is_used(self):
        data = SimpleNamespace(rows=[dict(vertical=v) for v in ("Goods", "Services", "Services")],
                               row_ranges=[(0, 1), (1, 3), (3, 3)])
        head = [0.1, 0.2, 0]
        result = blend(data, [1, 0.8, 0.8], head, [float("nan"), 0.6, 0.2])
        self.assertEqual(result, [0.1, 0.4, 0])
        self.assertEqual(head, [0.1, 0.2, 0])
