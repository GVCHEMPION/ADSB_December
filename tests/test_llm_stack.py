import unittest
from types import SimpleNamespace

import numpy as np

from candidates import Candidate, extract_candidates
from llm_rewriting import source_sha256
from llm_stack import EXTRA_KEYS, LLM_DIM, TAG_KEYS, matrix, mix
from structural_features import STACK_DIM, matrix as structural_matrix


BASE = [0.2, 0.8]
LEGACY = [0.4, 0.6]
LLM = [0.1, 0.9]


def dataset(target="200"):
    row = {
        "chat_id": "a", "group": "g", "vertical": "Goods", "target": target,
        "messages": [{"side": False, "text": "100 и 200"}],
    }
    candidates = extract_candidates(row["messages"])
    data = SimpleNamespace(rows=[row], candidates=candidates, row_ranges=[(0, len(candidates))])
    return row, data


def annotations(row, tags=None):
    candidates = extract_candidates(row["messages"])
    selected = tags or {}
    return {"a": {
        "source_sha256": source_sha256(row),
        "tags": {f"c{index}": list(selected.get(index, ())) for index in range(len(candidates))},
    }}


def extended(data, notes=None, base=None, legacy=None, llm=None):
    values = base or BASE
    return matrix(data, values, legacy or LEGACY, llm or LLM, notes or {})


class MixTests(unittest.TestCase):
    def test_endpoints_match_known_blends(self):
        for actual, expected in (
            (mix(BASE, LEGACY, LLM, 0.0), [0.3, 0.7]),
            (mix(BASE, LEGACY, LLM, 1.0), [0.15, 0.85]),
            (mix(BASE, LEGACY, LLM, 0.5), [0.225, 0.775]),
        ):
            for left, right in zip(actual, expected):
                self.assertAlmostEqual(left, right, places=12)

    def test_bad_alpha_is_rejected(self):
        for alpha in (True, -0.1, 1.1, "0.5", float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "alpha"):
                mix(BASE, LEGACY, LLM, alpha)

    def test_bad_scores_are_rejected(self):
        cases = (
            ([0.5], [0.5, 0.5], [0.5, 0.5], "count"),
            ([0.5, 0.5], [0.5], [0.5, 0.5], "count"),
            ([0.5, 0.5], [0.5, 0.5], [0.5], "count"),
            ([0.5, 1.5], [0.5, 0.5], [0.5, 0.5], "within"),
            ([0.5, -0.1], [0.5, 0.5], [0.5, 0.5], "within"),
            ([0.5, float("nan")], [0.5, 0.5], [0.5, 0.5], "finite"),
            ([0.5, True], [0.5, 0.5], [0.5, 0.5], "numeric"),
            ([0.5, "x"], [0.5, 0.5], [0.5, 0.5], "numeric"),
            ("bad", [0.5, 0.5], [0.5, 0.5], "sequence"),
            (None, [0.5, 0.5], [0.5, 0.5], "required"),
        )
        for base, legacy, llm, message in cases:
            with self.assertRaisesRegex(ValueError, message):
                mix(base, legacy, llm, 0.5)


class MatrixTests(unittest.TestCase):
    def test_width_and_original_columns_are_preserved(self):
        row, data = dataset()
        self.assertEqual(len(data.candidates), 2)
        result = extended(data)
        original = structural_matrix(data, BASE, LEGACY, stacked=True)
        self.assertEqual(result.shape, (2, LLM_DIM))
        self.assertEqual(LLM_DIM, STACK_DIM + 20)
        self.assertEqual(len(EXTRA_KEYS), 20)
        self.assertTrue(np.allclose(result[:, :STACK_DIM], original))
        self.assertTrue(np.isfinite(result).all())

    def test_target_is_not_an_input(self):
        _, first = dataset("200")
        _, second = dataset("999")
        self.assertTrue(np.array_equal(extended(first), extended(second)))

    def test_neutral_annotation_is_available_and_zero(self):
        row, data = dataset()
        result = extended(data, annotations(row))
        offset = STACK_DIM + len(EXTRA_KEYS) - 1
        self.assertTrue(np.all(result[:, offset] == 1.0))
        start = STACK_DIM + 8
        self.assertTrue(np.all(result[:, start:offset] == 0.0))

    def test_missing_annotation_is_zero(self):
        _, data = dataset()
        result = extended(data)
        offset = STACK_DIM + len(EXTRA_KEYS) - 1
        self.assertTrue(np.all(result[:, offset] == 0.0))
        self.assertTrue(np.all(result[:, STACK_DIM + 8:offset] == 0.0))

    def test_tags_follow_fixed_order(self):
        row, data = dataset()
        result = extended(data, annotations(row, {0: ("budget",), 1: ("bid",)}))
        budget = STACK_DIM + 8 + TAG_KEYS.index("budget")
        bid = STACK_DIM + 8 + TAG_KEYS.index("bid")
        self.assertEqual(result[0, budget], 1.0)
        self.assertEqual(result[0, bid], 0.0)
        self.assertEqual(result[1, budget], 0.0)
        self.assertEqual(result[1, bid], 1.0)

    def test_annotation_source_and_ids_are_checked(self):
        row, data = dataset()
        wrong_source = annotations(row)
        wrong_source["a"]["source_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "source hash"):
            extended(data, wrong_source)
        wrong_ids = annotations(row)
        wrong_ids["a"]["tags"] = {"c0": []}
        with self.assertRaisesRegex(ValueError, "candidate ids"):
            extended(data, wrong_ids)

    def test_bad_annotation_types_and_labels_are_rejected(self):
        row, data = dataset()
        cases = []
        value = annotations(row)
        value["a"] = []
        cases.append((value, "mapping"))
        value = annotations(row)
        value["a"]["tags"] = []
        cases.append((value, "tags"))
        value = annotations(row)
        value["a"]["tags"]["c0"] = "budget"
        cases.append((value, "sequence"))
        value = annotations(row)
        value["a"]["tags"]["c0"] = [1]
        cases.append((value, "not a string"))
        value = annotations(row)
        value["a"]["tags"]["c0"] = ["unknown"]
        cases.append((value, "unknown"))
        value = annotations(row)
        value["a"]["tags"]["c0"] = ["budget", "budget"]
        cases.append((value, "duplicates"))
        for value, message in cases:
            with self.assertRaisesRegex(ValueError, message):
                extended(data, value)

    def test_candidate_order_is_bound(self):
        row, data = dataset()
        reordered = SimpleNamespace(
            rows=data.rows, candidates=list(reversed(data.candidates)),
            row_ranges=data.row_ranges,
        )
        with self.assertRaisesRegex(ValueError, "order differs"):
            extended(reordered, annotations(row))

    def test_seller_and_mutated_spans_are_rejected(self):
        row = {
            "chat_id": "a", "group": "g", "vertical": "Goods",
            "messages": [{"side": True, "text": "100"}],
        }
        candidates = [Candidate(0, 0, 3, "100", 100.0)]
        seller = SimpleNamespace(rows=[row], candidates=candidates, row_ranges=[(0, len(candidates))])
        with self.assertRaisesRegex(ValueError, "buyer"):
            extended(seller, base=[0.2], legacy=[0.4], llm=[0.1])
        row, data = dataset()
        mutated = SimpleNamespace(
            rows=data.rows,
            candidates=[Candidate(0, 0, 3, "999", 999.0), data.candidates[1]],
            row_ranges=data.row_ranges,
        )
        with self.assertRaisesRegex(ValueError, "source slice"):
            extended(mutated)


if __name__ == "__main__":
    unittest.main()
