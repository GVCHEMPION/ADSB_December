import unittest
from unittest.mock import patch

import numpy as np

from vertical_experts import VERTICALS, augment, predict
from vertical_stack import experts
from baseline import Encoded


class ExpertTests(unittest.TestCase):
    def test_scatter_rows_and_candidates_preserves_order(self):
        data = Encoded([dict(group=str(i), chat_id=str(i), vertical=v, target="NONE",
                             messages=[dict(side=False, text="нет" if i == 0 else "500 или 700")])
                        for i, v in enumerate(list(VERTICALS) + list(reversed(VERTICALS)))])
        x = np.arange(len(data.candidates)) / 100

        def fake(train, test, left, right):
            self.assertEqual(len({r["vertical"] for r in train.rows + test.rows}), 1)
            p = [int(r["chat_id"]) / 10 for r in test.rows]
            return dict(oof=left.tolist(), body=right.tolist(), row_probabilities=p, probabilities=p,
                        texts=["NONE"] * len(p), thresholds=dict.fromkeys(VERTICALS, 1.1))

        with patch("vertical_stack.run_body", side_effect=fake):
            result = experts(data, data, x, x)
        self.assertEqual(result["body"], x.tolist())
        self.assertEqual(result["probabilities"], [i / 10 for i in range(len(data.rows))])

    def test_keep_question_and_candidate(self):
        self.assertEqual(augment("ещё,  [сумма] — за # ₽?"), "еще [сумма] за # ?")

    def test_routes_do_not_share_training_labels(self):
        docs = [(v, "за [сумма] заберу") for v in VERTICALS for _ in range(4)]
        labels = np.array([0, 0, 1, 1] * len(VERTICALS))
        queries = list(reversed(docs))
        for aug in (False, True):
            before, _ = predict((docs, queries, queries), labels, True, aug)
            changed = labels.copy()
            changed[0] = 1
            after, _ = predict((docs, queries, queries), changed, True, aug)
            self.assertTrue(np.all(after[-4:] > before[-4:]))
            self.assertTrue(np.array_equal(before[:-4], after[:-4]))
