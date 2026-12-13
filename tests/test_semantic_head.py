import unittest
from unittest.mock import patch

import torch

import semantic_head as head
from baseline import Encoded
from llm_rewriting import source_sha256
from llm_stack import TAG_KEYS
from refusal import _features as base_features


def make_data(specs):
    rows = []
    for spec in specs:
        rows.append({
            "chat_id": spec["chat_id"], "group": spec.get("group", spec["chat_id"]),
            "vertical": spec.get("vertical", "Goods"), "target": spec.get("target", "NONE"),
            "messages": [{"side": False, "text": text} for text in spec["messages"]],
        })
    return Encoded(rows)


def annotation(row, tags):
    return {"source_sha256": source_sha256(row), "tags": tags}


def two_candidate_data():
    return make_data([
        {"chat_id": "a", "target": "500", "messages": ["500 и 500"]},
        {"chat_id": "b", "target": "700", "messages": ["700"]},
    ])


def training_records():
    data = make_data([
        {"chat_id": "p", "target": "500", "messages": ["500"]},
        {"chat_id": "q", "target": "NONE", "messages": ["700"]},
        {"chat_id": "r", "target": "300", "messages": ["300"]},
    ])
    rows = data.rows
    annotations = {
        "p": annotation(rows[0], {"c0": ["budget"]}),
        "q": annotation(rows[1], {"c0": []}),
        "r": annotation(rows[2], {"c0": ["fee"]}),
    }
    return head.make_semantic_records(data, [0.9, 0.2, 0.7], annotations)


class RecordTests(unittest.TestCase):
    def test_width_and_tag_order(self):
        data = two_candidate_data()
        rows = data.rows
        annotations = {
            "a": annotation(rows[0], {"c0": ["question"], "c1": ["fee"]}),
            "b": annotation(rows[1], {"c0": ["bid", "accept"]}),
        }
        records = head.make_semantic_records(data, [0.2, 0.9, 0.5], annotations)
        self.assertEqual(head.N_FEATURES, 29)
        self.assertEqual(head.TAG_WIDTH, len(TAG_KEYS))
        for record in records:
            vector = head.features(record)
            self.assertEqual(len(vector), 29)
            self.assertEqual(vector[:17], list(base_features(record)))
            self.assertEqual(vector[17:28], [float(value) for value in record["tags"]])
            self.assertEqual(vector[28], record["annotation_available"])

    def test_duplicate_text_uses_selected_occurrence(self):
        data = two_candidate_data()
        row = data.rows[0]
        annotations = {
            "a": annotation(row, {"c0": ["question"], "c1": ["fee"]}),
            "b": annotation(data.rows[1], {"c0": []}),
        }
        records = head.make_semantic_records(data, [0.2, 0.9, 0.5], annotations)
        self.assertEqual(records[0]["text"], "500")
        expected = [1.0 if name in {"fee"} else 0.0 for name in TAG_KEYS]
        self.assertEqual(records[0]["tags"], expected)
        self.assertEqual(records[0]["annotation_available"], 1.0)
        reversed_scores = head.make_semantic_records(data, [0.9, 0.2, 0.5], annotations)
        expected_first = [1.0 if name in {"question"} else 0.0 for name in TAG_KEYS]
        self.assertEqual(reversed_scores[0]["tags"], expected_first)

    def test_strict_max_tie_uses_first_occurrence(self):
        data = two_candidate_data()
        row = data.rows[0]
        annotations = {
            "a": annotation(row, {"c0": ["question"], "c1": ["fee"]}),
            "b": annotation(data.rows[1], {"c0": []}),
        }
        records = head.make_semantic_records(data, [0.5, 0.5, 0.4], annotations)
        expected = [1.0 if name in {"question"} else 0.0 for name in TAG_KEYS]
        self.assertEqual(records[0]["tags"], expected)
        self.assertEqual(records[0]["score"], 0.5)

    def test_missing_annotation_is_zero(self):
        data = two_candidate_data()
        records = head.make_semantic_records(data, [0.3, 0.6, 0.4], {})
        for record in records:
            self.assertEqual(record["tags"], [0.0] * head.TAG_WIDTH)
            self.assertEqual(record["annotation_available"], 0.0)

    def test_empty_row_is_zero_and_fixed(self):
        data = make_data([
            {"chat_id": "a", "target": "NONE", "messages": ["привет"]},
            {"chat_id": "b", "target": "500", "messages": ["500"]},
        ])
        rows = data.rows
        annotations = {
            "a": annotation(rows[0], {}),
            "b": annotation(rows[1], {"c0": ["budget"]}),
        }
        records = head.make_semantic_records(data, [0.8], annotations)
        self.assertEqual(records[0]["text"], "NONE")
        self.assertEqual(records[0]["tags"], [0.0] * head.TAG_WIDTH)
        model = head.fit_semantic_rejector(training_records())
        self.assertEqual(head.semantic_scores(model, [records[0]]), [0.0])
        with self.assertRaises(ValueError):
            head.fit_semantic_rejector(records)

    def test_tag_tampering_is_rejected(self):
        data = two_candidate_data()
        row = data.rows[0]
        cases = [
            {"a": {"source_sha256": "bad", "tags": {"c0": [], "c1": []}},
             "b": annotation(data.rows[1], {"c0": []})},
            {"a": annotation(row, {"c0": []}),
             "b": annotation(data.rows[1], {"c0": []})},
            {"a": annotation(row, {"c0": ["unknown"], "c1": []}),
             "b": annotation(data.rows[1], {"c0": []})},
            {"a": {"source_sha256": source_sha256(row),
                   "tags": {"c0": [], "c1": []}, "extra": 1},
             "b": annotation(data.rows[1], {"c0": []})},
        ]
        for annotations in cases:
            with self.assertRaises(ValueError):
                head.make_semantic_records(data, [0.2, 0.9, 0.5], annotations)

    def test_target_does_not_enter_features(self):
        records = training_records()
        record = records[0]
        changed = dict(record, target="other")
        self.assertEqual(head.features(record), head.features(changed))
        self.assertEqual(head.train_labels([record]), [1.0])
        self.assertEqual(head.train_labels([changed]), [0.0])

    def test_only_tail_twelve_inputs_change(self):
        records = training_records()
        first = dict(records[0])
        second = dict(records[0], tags=[0.0] * head.TAG_WIDTH, annotation_available=0.0)
        left = head.features(first)
        right = head.features(second)
        self.assertEqual(left[:17], right[:17])
        self.assertEqual(left[17:], [1.0 if name in {"budget"} else 0.0 for name in TAG_KEYS] + [1.0])

    def test_wrong_raw_best_is_a_negative_label(self):
        data = make_data([{"chat_id": "a", "target": "500", "messages": ["500 и 900"]}])
        annotations = {"a": annotation(data.rows[0], {"c0": [], "c1": []})}
        records = head.make_semantic_records(data, [0.2, 0.9], annotations)
        self.assertEqual(records[0]["text"], "900")
        self.assertEqual(head.train_labels(records), [0.0])


class FitTests(unittest.TestCase):
    def test_train_only_normalization(self):
        train = training_records()
        extra = make_data([{"chat_id": "x", "target": "100", "messages": ["100"]}])
        rows = extra.rows
        evaluation = head.make_semantic_records(
            extra, [0.95], {"x": annotation(rows[0], {"c0": ["accept"]})})
        model = head.fit_semantic_rejector(train)
        matrix = torch.tensor([head.features(record) for record in train
                               if record["text"] != "NONE"], dtype=torch.float32)
        self.assertTrue(torch.allclose(model.mean, matrix.mean(dim=0)))
        never_index = 17 + TAG_KEYS.index("comparison")
        self.assertEqual(float(model.std[never_index]), 1.0)
        self.assertAlmostEqual(
            float(model.mean[17 + TAG_KEYS.index("budget")]), 1.0 / 3.0, places=6)
        scores = head.semantic_scores(model, evaluation)
        self.assertEqual(len(scores), 1)
        self.assertTrue(0.0 <= scores[0] <= 1.0)

    def test_train_class_guard(self):
        records = training_records()
        only_positive = [record for record in records if record["text"] == record["target"]]
        only_negative = [dict(record, target="NONE") for record in records]
        with self.assertRaises(ValueError):
            head.fit_semantic_rejector(only_positive)
        with self.assertRaises(ValueError):
            head.fit_semantic_rejector(only_negative)
        with self.assertRaises(ValueError):
            head.fit_semantic_rejector([])

    def test_missing_target_is_rejected(self):
        records = [dict(record) for record in training_records()]
        for record in records:
            record.pop("target")
        with self.assertRaises(ValueError):
            head.fit_semantic_rejector(records)

    def test_fixed_optimizer_settings(self):
        calls = []
        real = torch.optim.AdamW

        def wrapper(parameters, **kwargs):
            calls.append(kwargs)
            return real(parameters, **kwargs)

        steps = []
        real_loss = torch.nn.functional.binary_cross_entropy_with_logits

        def loss_wrapper(*args, **kwargs):
            steps.append(1)
            return real_loss(*args, **kwargs)

        with patch.object(torch.optim, "AdamW", side_effect=wrapper), patch.object(
                torch.nn.functional, "binary_cross_entropy_with_logits",
                side_effect=loss_wrapper):
            head.fit_semantic_rejector(training_records())
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["lr"], 0.03)
        self.assertEqual(calls[0]["weight_decay"], 0.1)
        self.assertEqual(len(steps), head.STEPS)
        self.assertEqual(head.STEPS, 200)
        self.assertEqual(head.SEED, 731)


if __name__ == "__main__":
    unittest.main()
