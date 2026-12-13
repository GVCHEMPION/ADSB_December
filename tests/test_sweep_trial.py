import unittest
from copy import deepcopy

import numpy as np

from baseline import Encoded
from sweep_audit import VERTICALS, replay, score
from sweep_models import MAX_TOTAL, REPOS, REQUIRED, check
from sweep_trial import augment, origin


class SweepTests(unittest.TestCase):
    def test_decision_replay(self):
        rows = [dict(vertical=v, target="500", messages=[dict(side=False, text="500 или 900")])
                for v in VERTICALS]
        texts = ["500", "NONE", "900", "500"]
        result = dict(texts=texts, thresholds=dict.fromkeys(VERTICALS, 0.5),
                      probabilities=[0.5, 0.2, 0.7, 0.8], body=[0.5, 0.5, 1, 0, 0, 1, 1, 0],
                      metrics=score(rows, texts))
        self.assertEqual(result["metrics"]["macro_f1"], 0.5)
        self.assertEqual(replay(rows, result), texts)
        result["texts"] = ["NONE"] * 4
        with self.assertRaises(ValueError):
            replay(rows, result)

    def test_pins_and_total(self):
        plan = {key: {"repo": repo, "revision": rev,
                      "files": {name: {"size": 1, "sha256": "0" * 64} for name in REQUIRED}}
                for key, (repo, rev) in REPOS.items()}
        self.assertEqual(check(plan), len(plan) * len(REQUIRED))
        for field, value in (("revision", "main"), ("repo", "other")):
            with self.assertRaises(ValueError):
                check(dict(plan, kasya=dict(plan["kasya"], **{field: value})))
        unsafe = deepcopy(plan)
        unsafe["kasya"]["files"]["model.py"] = {"size": 1}
        with self.assertRaises(ValueError):
            check(unsafe)
        plan["kasya"]["files"]["model.safetensors"]["size"] = MAX_TOTAL
        with self.assertRaises(ValueError):
            check(plan)

    def test_origin_per_occurrence(self):
        row = dict(chat_id="1", vertical="Services",
                   messages=[dict(side=i == 1, text=t) for i, t in enumerate(("500", "500", "500 или 900"))])
        before = deepcopy(row)
        self.assertEqual(origin(Encoded([row])), [[0, 1, 1], [1, 0, 1], [0, 0, 0]])
        self.assertEqual(row, before)

    def test_dual(self):
        matrix = np.zeros((2, 131), dtype=np.float32)
        dual = augment(matrix, None, "dual", [0.75, 0.25], [0.25, 0.5])
        self.assertEqual(dual[:, -2:].tolist(), [[0.25, 0.5], [0.5, -0.25]])
        self.assertEqual(dual.dtype, matrix.dtype)
        with self.assertRaises(ValueError):
            augment(matrix, None, "dual", [0.5], [0.5, 0.6])
