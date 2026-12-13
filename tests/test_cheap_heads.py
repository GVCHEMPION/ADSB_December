import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import cheap_heads as heads
from baseline import Encoded
from llm_stack import TAG_KEYS
from refusal import _features as refusal_features
from refusal import make_records
from semantic_head import make_semantic_records


def make_data(specs):
    rows = []
    for spec in specs:
        rows.append({
            "chat_id": spec["chat_id"], "group": spec.get("group", spec["chat_id"]),
            "vertical": spec.get("vertical", "Goods"), "target": spec.get("target", "NONE"),
            "messages": [{"side": False, "text": text} for text in spec["messages"]],
        })
    return Encoded(rows)


def semantic_training():
    data = make_data([
        {"chat_id": "p", "target": "500", "messages": ["500"]},
        {"chat_id": "q", "target": "NONE", "messages": ["привет"]},
        {"chat_id": "r", "target": "300", "messages": ["300"]},
        {"chat_id": "s", "target": "NONE", "messages": ["700"]},
    ])
    return make_semantic_records(data, [0.9, 0.7, 0.2], {})


def balanced_training(extra=None):
    specs = [
        {"chat_id": "a", "vertical": "Goods", "target": "100", "messages": ["100"]},
        {"chat_id": "b", "vertical": "Realty", "target": "200", "messages": ["200"]},
        {"chat_id": "c", "vertical": "Realty", "target": "NONE", "messages": ["201"]},
        {"chat_id": "d", "vertical": "Services", "target": "300", "messages": ["300"]},
        {"chat_id": "e", "vertical": "Services", "target": "NONE", "messages": ["301"]},
        {"chat_id": "f", "vertical": "Services", "target": "302", "messages": ["302"]},
        {"chat_id": "g", "vertical": "Transport", "target": "400", "messages": ["400"]},
        {"chat_id": "h", "vertical": "Transport", "target": "NONE", "messages": ["401"]},
        {"chat_id": "i", "vertical": "Transport", "target": "402", "messages": ["402"]},
        {"chat_id": "j", "vertical": "Transport", "target": "403", "messages": ["403"]},
    ]
    if extra:
        specs.extend(extra)
    rows = [{
        "chat_id": spec["chat_id"], "group": spec["chat_id"], "vertical": spec["vertical"],
        "target": spec["target"],
        "messages": [{"side": False, "text": text} for text in spec["messages"]],
    } for spec in specs]
    return make_records(Encoded(rows), [0.5 + 0.01 * index for index in range(len(rows))])


def cross_entropy(logits, labels):
    return torch.nn.functional.binary_cross_entropy_with_logits(
        logits, labels, reduction="none")


class ConstantTests(unittest.TestCase):
    def test_pins(self):
        self.assertEqual(heads.NONLINEAR_FEATURES, 29)
        self.assertEqual(heads.BALANCED_FEATURES, 17)
        self.assertEqual(heads.HIDDEN_WIDTH, 8)
        self.assertEqual(heads.STEPS, 200)
        self.assertEqual(heads.LR, 0.03)
        self.assertEqual(heads.WEIGHT_DECAY, 0.1)
        self.assertEqual(heads.SEED, 731)
        self.assertTrue(issubclass(heads.NonlinearRejectionModel, torch.nn.Module))


class NonlinearModelTests(unittest.TestCase):
    def test_shape_and_nonlinear_interaction(self):
        model = heads.NonlinearRejectionModel()
        self.assertEqual(model.hidden.in_features, 29)
        self.assertEqual(model.hidden.out_features, 8)
        self.assertEqual(model.output.in_features, 8)
        matrix = torch.rand(4, 29)
        output = model(matrix)
        self.assertEqual(tuple(output.shape), (4,))
        loss = output.sum()
        loss.backward()
        for parameter in model.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())
        torch.manual_seed(17)
        model = heads.NonlinearRejectionModel()
        with torch.no_grad():
            model.hidden.weight.normal_(0.0, 1.0)
            model.output.weight.normal_(0.0, 1.0)
        inputs = torch.zeros(1, 29, requires_grad=True)
        gradient = torch.autograd.grad(model(inputs).sum(), inputs, create_graph=True)[0]
        mixed = torch.autograd.grad(gradient[0, 0], inputs)[0]
        self.assertGreater(float(mixed[0, 1].abs()), 1e-7)

    def test_output_is_logit(self):
        model = heads.NonlinearRejectionModel()
        with torch.no_grad():
            model.output.bias.fill_(5.0)
            model.output.weight.zero_()
        self.assertGreater(float(model(torch.zeros(1, 29))[0].detach()), 1.0)


class NonlinearFitTests(unittest.TestCase):
    def test_train_only_normalization_and_none_exclusion(self):
        records = semantic_training()
        model = heads.fit_nonlinear_rejector(records)
        training = [record for record in records if record["text"] != "NONE"]
        matrix = heads.nonlinear_matrix(training)
        self.assertTrue(torch.allclose(model.mean, matrix.mean(dim=0)))
        std = matrix.std(dim=0, unbiased=False)
        expected = torch.where(std < 1e-6, torch.ones_like(std), std)
        self.assertTrue(torch.allclose(model.std, expected))
        self.assertEqual(len(training), 3)
        self.assertEqual(heads.nonlinear_scores(model, [records[1]]), [0.0])

    def test_train_class_and_target_guards(self):
        records = semantic_training()
        with self.assertRaises(ValueError):
            heads.fit_nonlinear_rejector(records[:1] + [records[2]])
        with self.assertRaises(ValueError):
            heads.fit_nonlinear_rejector([records[1]])
        missing = [dict(record) for record in records]
        for record in missing:
            record.pop("target")
        with self.assertRaises(ValueError):
            heads.fit_head(missing, "nonlinear")
        with self.assertRaises(ValueError):
            heads.fit_head(records, "unknown")

    def test_wrong_raw_best_is_negative_label(self):
        data = make_data([{"chat_id": "a", "target": "500", "messages": ["500 и 900"]}])
        records = make_semantic_records(data, [0.2, 0.9], {})
        self.assertEqual(records[0]["text"], "900")
        self.assertEqual(heads.train_labels(records), [0.0])

    def test_seed_reproducibility_and_reload(self):
        records = semantic_training()
        first = heads.fit_nonlinear_rejector(records, seed=731)
        second = heads.fit_nonlinear_rejector(records, seed=731)
        evaluation = [records[0]]
        self.assertEqual(heads.nonlinear_scores(first, evaluation),
                         heads.nonlinear_scores(second, evaluation))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "head.pt"
            torch.save(first.state_dict(), path)
            loaded = heads.NonlinearRejectionModel()
            loaded.load_state_dict(torch.load(path))
            self.assertEqual(heads.nonlinear_scores(first, evaluation),
                             heads.nonlinear_scores(loaded, evaluation))

    def test_fixed_optimizer_settings(self):
        calls = []
        real = torch.optim.AdamW

        def wrapper(parameters, **kwargs):
            calls.append(kwargs)
            return real(parameters, **kwargs)

        with patch.object(torch.optim, "AdamW", side_effect=wrapper):
            heads.fit_nonlinear_rejector(semantic_training())
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["lr"], 0.03)
        self.assertEqual(calls[0]["weight_decay"], 0.1)


class BalancedObjectiveTests(unittest.TestCase):
    def test_weights_and_weighted_loss_equal_category_mean(self):
        records = balanced_training()
        counts, weights = heads.category_weights(records)
        self.assertEqual(counts, {"Goods": 1, "Realty": 2, "Services": 3, "Transport": 4})
        self.assertEqual(len(weights), len(records))
        for record, weight in zip(records, weights):
            self.assertAlmostEqual(
                weight, len(records) / (4 * counts[record["vertical"]]), places=9)
        logits = torch.linspace(-2.0, 2.0, len(records))
        labels = torch.tensor(heads.train_labels(records))
        weighted = heads.weighted_bce(logits, labels, torch.tensor(weights))
        means = []
        for vertical in counts:
            selected = [index for index, record in enumerate(records)
                        if record["vertical"] == vertical]
            means.append(float(cross_entropy(
                logits[selected], labels[selected]).mean()))
        self.assertAlmostEqual(float(weighted), sum(means) / 4, places=6)
        metadata = heads.fit_metadata(records)
        self.assertEqual(metadata["rows"], len(records))
        self.assertEqual(metadata["categories"], counts)
        for vertical in counts:
            self.assertAlmostEqual(
                metadata["weight_sums"][vertical], len(records) / 4, places=9)

    def test_whole_category_replication_is_invariant(self):
        records = balanced_training()
        logits = torch.linspace(-1.5, 1.5, len(records))
        labels = torch.tensor(heads.train_labels(records))
        _, weights = heads.category_weights(records)
        base = heads.weighted_bce(logits, labels, torch.tensor(weights))
        tripled = [index for index, record in enumerate(records)
                   if record["vertical"] == "Goods"]
        order = [index for index in range(len(records)) if index not in tripled]
        order += tripled * 3
        replicated = [records[index] for index in order]
        _, replicated_weights = heads.category_weights(replicated)
        value = heads.weighted_bce(
            logits[order], labels[order], torch.tensor(replicated_weights))
        self.assertAlmostEqual(float(base), float(value), places=6)

    def test_absent_category_fails_closed(self):
        records = balanced_training()
        records = [record for record in records if record["vertical"] != "Transport"]
        with self.assertRaises(ValueError):
            heads.category_weights(records)
        with self.assertRaises(ValueError):
            heads.fit_balanced_rejector(records)

    def test_fit_statistics_are_unweighted_and_training_only(self):
        records = balanced_training()
        model = heads.fit_balanced_rejector(records)
        matrix = heads.balanced_matrix(records)
        self.assertTrue(torch.allclose(model.mean, matrix.mean(dim=0)))
        std = matrix.std(dim=0, unbiased=False)
        self.assertTrue(torch.allclose(
            model.std, torch.where(std < 1e-6, torch.ones_like(std), std)))
        metadata = heads.fit_metadata(records)
        self.assertEqual(model.fit_metadata, metadata)
        with_none = records + [dict(records[0], text="NONE")]
        self.assertEqual(heads.fit_metadata(with_none), metadata)

    def test_balanced_features_ignore_tags(self):
        records = balanced_training()
        tagged = [dict(record, tags=[1.0] * len(TAG_KEYS), annotation_available=1.0)
                  for record in records]
        self.assertTrue(torch.equal(
            heads.balanced_matrix(records), heads.balanced_matrix(tagged)))
        first = heads.fit_balanced_rejector(records, seed=731)
        second = heads.fit_balanced_rejector(tagged, seed=731)
        evaluation = records[:2]
        self.assertEqual(heads.balanced_scores(first, evaluation),
                         heads.balanced_scores(second, evaluation))

    def test_balanced_mean_features_exclude_none_rows(self):
        records = balanced_training()
        training = [record for record in records if record["text"] != "NONE"]
        model = heads.fit_balanced_rejector(records)
        matrix = torch.tensor([refusal_features(record) for record in training])
        self.assertEqual(matrix.shape[1], 17)
        self.assertTrue(torch.allclose(model.mean, matrix.mean(dim=0)))

    def test_balanced_labels_and_scores(self):
        data = make_data([{"chat_id": "a", "target": "500", "messages": ["500 и 900"]}])
        records = make_records(data, [0.2, 0.9])
        self.assertEqual(heads.train_labels(records), [0.0])
        model = heads.fit_balanced_rejector(balanced_training())
        self.assertEqual(heads.balanced_scores(model, [dict(records[0], text="NONE")]), [0.0])
        self.assertEqual(heads.head_scores(model, records, "balanced"),
                         heads.balanced_scores(model, records))
        with self.assertRaises(ValueError):
            heads.head_scores(model, records, "unknown")

    def test_balanced_optimizer_uses_unweighted_reduction_none(self):
        calls = []
        real = torch.optim.AdamW
        reductions = []
        real_loss = torch.nn.functional.binary_cross_entropy_with_logits

        def wrapper(parameters, **kwargs):
            calls.append(kwargs)
            return real(parameters, **kwargs)

        def loss_wrapper(*args, **kwargs):
            reductions.append(kwargs.get("reduction", "mean"))
            return real_loss(*args, **kwargs)

        with patch.object(torch.optim, "AdamW", side_effect=wrapper), patch.object(
                torch.nn.functional, "binary_cross_entropy_with_logits",
                side_effect=loss_wrapper):
            heads.fit_balanced_rejector(balanced_training())
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["lr"], 0.03)
        self.assertEqual(calls[0]["weight_decay"], 0.1)
        self.assertEqual(reductions, ["none"] * heads.STEPS)

    def test_balanced_seed_reproducibility_and_reload(self):
        records = balanced_training()
        first = heads.fit_balanced_rejector(records, seed=731)
        second = heads.fit_balanced_rejector(records, seed=731)
        evaluation = records[:3]
        self.assertEqual(heads.balanced_scores(first, evaluation),
                         heads.balanced_scores(second, evaluation))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "head.pt"
            torch.save(first.state_dict(), path)
            loaded = heads.RejectionModel()
            loaded.load_state_dict(torch.load(path))
            self.assertEqual(heads.balanced_scores(first, evaluation),
                             heads.balanced_scores(loaded, evaluation))


if __name__ == "__main__":
    unittest.main()
