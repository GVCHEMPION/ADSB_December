import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from baseline import Encoded, Model, clean_train, error_cause, evaluate, partition, run, tune_thresholds, write_predictions
from validate_submission import validate


def row(identifier, target="NONE", vertical="Goods", text="За 12,5к заберу"):
    import json
    messages = [{"side": False, "text": text}]
    return {"chat_id": identifier, "target": target, "vertical": vertical,
            "payload": json.dumps(messages), "messages": messages}


class BaselineTests(unittest.TestCase):
    def test_exact_f1(self):
        best = [(row("1", "12,5к"), 0.9, "12,5к"),
                (row("2", "100"), 0.8, "200"),
                (row("3"), 0.7, "300"),
                (row("4", "400"), 0.1, "400"),
                (row("5"), 0.1, "NONE")]
        metrics = evaluate(best, dict.fromkeys(("Goods", "Transport", "Realty", "Services"), 0.5))
        self.assertEqual(metrics["Goods"], {"T": 3, "P": 3, "C": 1, "f1": 1 / 3})

    def test_threshold_ties(self):
        best = [(row("1", "10"), 0.8, "10"), (row("2"), 0.8, "20")]
        thresholds = tune_thresholds(best)
        self.assertEqual(thresholds["Goods"], 0.8)
        self.assertEqual(evaluate(best, thresholds)["Goods"]["P"], 2)

    def test_threshold_no_correct(self):
        thresholds = tune_thresholds([(row("1"), 0.9, "20")])
        self.assertGreater(thresholds["Goods"], 1)

    def test_clean_conflicts_and_duplicates(self):
        rows = [row("1", "10"), row("1"), row("2", text="Привет"), row("2", text="Привет")]
        cleaned, stats = clean_train(rows)
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(stats["conflicting_rows_removed"], 2)
        self.assertEqual(stats["duplicate_rows_removed"], 1)

    def test_external_overlap(self):
        cleaned, stats = clean_train([row("1"), row("2", text="Иное")], [row("9")])
        self.assertEqual([r["chat_id"] for r in cleaned], ["2"])
        self.assertEqual(stats["external_overlap_rows_removed"], 1)

    def test_groups_do_not_cross_splits(self):
        cleaned, _ = clean_train([row("1", text="Привет"), row("2", text=" Привет ")])
        splits = partition(cleaned)
        occupied = [name for name, rows in splits.items() if rows]
        self.assertEqual(len(occupied), 1)

    def test_output_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "answer.csv"
            write_predictions(path, [(row("007"), 0.9, "12,5к"), (row("008"), 0, "NONE")], {"Goods": 0.5})
            with path.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows, [{"chat_id": "007", "target_price": "12,5к"},
                                    {"chat_id": "008", "target_price": "NONE"}])

    def test_duplicate_output_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                write_predictions(Path(folder) / "answer.csv",
                                  [(row("007"), 0, "NONE"), (row("007"), 0, "NONE")], {"Goods": 0.5})

    def test_error_causes(self):
        self.assertEqual(error_cause("10", "20", {"20"}), "candidate_missing")
        self.assertEqual(error_cause("10", "20", {"10", "20"}), "wrong_candidate")
        self.assertEqual(error_cause("10", "10", {"10"}), "rejected_correct")
        self.assertEqual(error_cause("NONE", "10", {"10"}), "false_positive")

    def test_features_do_not_use_target(self):
        positive = Encoded([row("1", "12,5к")])
        negative = Encoded([row("1")])
        self.assertEqual(positive.flat, negative.flat)
        self.assertGreater(float(positive.labels.sum()), 0)
        self.assertEqual(float(negative.labels.sum()), 0)

    def test_model_gradient_and_serialization(self):
        data = Encoded([row("1", "12,5к")])
        model = Model()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        indices, offsets, labels = data.batch(0, len(data.candidates), "cpu")
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(indices, offsets), labels)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            expected = model(indices, offsets)
        self.assertTrue(bool(torch.isfinite(expected).all()))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pt"
            torch.save(model.state_dict(), path)
            restored = Model()
            restored.load_state_dict(torch.load(path, weights_only=True))
            with torch.no_grad():
                self.assertTrue(torch.equal(expected, restored(indices, offsets)))

    def test_submission_validation(self):
        import json
        with tempfile.TemporaryDirectory() as folder:
            test_path, answer_path = Path(folder) / "test.csv", Path(folder) / "answer.csv"
            with test_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["chat_id", "vertical", "payload"])
                writer.writerow(["007", "Goods", json.dumps([{"side": False, "text": "За 12,5к заберу"}])])
            write_predictions(answer_path, [(row("007"), 0.9, "12,5к")], {"Goods": 0.5})
            self.assertEqual(validate(test_path, answer_path)["positive"], {"Goods": 1})
            write_predictions(answer_path, [(row("007"), 0.9, "12500")], {"Goods": 0.5})
            with self.assertRaises(ValueError):
                validate(test_path, answer_path)

    def test_final_protocol(self):
        train = [row(str(i), str(1000 + i), text=f"За {1000 + i} заберу") for i in range(60)]
        validation = [row("validation", "9000", text="За 9000 заберу")]
        test = [row("test", text="За 8000 заберу")]
        train.append(row("overlap", "9000", text="За 9000 заберу"))
        captured = {}

        def fake_fit(fit, tune, epochs, device, select_epoch, learning_rate):
            captured["fit"] = {r["chat_id"] for r in fit.rows}
            captured["tune"] = {r["chat_id"] for r in tune.rows}
            self.assertEqual(epochs, 3)
            self.assertFalse(select_epoch)
            return {"state_dict": Model().state_dict(), "thresholds": dict.fromkeys(
                ("Goods", "Transport", "Realty", "Services"), 0.5),
                "epochs": epochs, "tune": {}}, []

        with tempfile.TemporaryDirectory() as folder:
            args = SimpleNamespace(final=True, output=folder, epochs=3, learning_rate=0.01)
            sources = {"train.csv": train, "val.csv": validation, "test.csv": test}
            with patch("baseline.load_rows", side_effect=lambda name: sources[name]), \
                    patch("baseline.fit_model", side_effect=fake_fit), \
                    patch("baseline.evaluate", wraps=evaluate) as evaluation:
                run(args)
            self.assertEqual(captured["fit"] | captured["tune"], {str(i) for i in range(60)})
            self.assertFalse(captured["fit"] & captured["tune"])
            evaluation.assert_called_once()
            self.assertEqual([r["chat_id"] for r, _, _ in evaluation.call_args.args[0]], ["validation"])
            self.assertTrue((Path(folder) / "answer.csv").exists())


if __name__ == "__main__":
    unittest.main()
