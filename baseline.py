import argparse
import csv
import hashlib
import json
import math
import random
import re
import time
import zlib
from array import array
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch import nn

from candidates import extract_candidates


VERTICALS = ("Goods", "Transport", "Realty", "Services")
DIMENSION = 1 << 19
TOKEN = re.compile(r"[а-яёa-z]+|#+|[!?₽$€]", re.I)
MASK = re.compile(r"<[^>]*>|\\u[0-9a-fA-F]{4}")


def load_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"chat_id", "vertical", "payload"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing columns in {path}")
        rows = list(reader)
    for row in rows:
        if row["vertical"] not in VERTICALS or not row["chat_id"]:
            raise ValueError("Invalid category or identifier")
        row["messages"] = json.loads(row["payload"])
        if not isinstance(row["messages"], list):
            raise ValueError("Messages must be a list")
        for message in row["messages"]:
            if type(message.get("side")) is not bool or not isinstance(message.get("text"), str):
                raise ValueError("Invalid message")
    return rows


def fingerprint(row):
    content = [(m["side"], " ".join(m["text"].lower().split())) for m in row["messages"]]
    return hashlib.sha256(json.dumps(content, ensure_ascii=False).encode()).hexdigest()


def clean_train(rows, excluded=()):
    parents = list(range(len(rows)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    seen = {}
    for i, row in enumerate(rows):
        for key in (("id", row["chat_id"]), ("payload", fingerprint(row))):
            if key in seen:
                parents[find(i)] = find(seen[key])
            else:
                seen[key] = i
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[find(i)].append(row)
    blocked_ids = {row["chat_id"] for row in excluded}
    blocked_payloads = {fingerprint(row) for row in excluded}
    result = []
    stats = Counter()
    for group in groups.values():
        if len({r["target"] for r in group}) != 1:
            stats["conflicting_rows_removed"] += len(group)
            continue
        if any(r["chat_id"] in blocked_ids or fingerprint(r) in blocked_payloads for r in group):
            stats["external_overlap_rows_removed"] += len(group)
            continue
        unique = {}
        for row in group:
            unique.setdefault((row["payload"], row["vertical"]), row)
        stats["duplicate_rows_removed"] += len(group) - len(unique)
        group_key = min(fingerprint(row) for row in group)
        for row in unique.values():
            row["group"] = group_key
            result.append(row)
    return result, dict(stats)


def partition(rows):
    splits = {"fit": [], "tune": [], "control": []}
    for row in rows:
        bucket = int(hashlib.sha256(("price-v1:" + row["group"]).encode()).hexdigest()[:8], 16) % 100
        split = "fit" if bucket < 70 else "tune" if bucket < 85 else "control"
        splits[split].append(row)
    return splits


def normalize(text):
    return re.sub(r"\s+", " ", re.sub(r"\d+", "#", MASK.sub(" ", text).lower()))


def feature_ids(row, candidate, candidates, semantic=False):
    messages = row["messages"]
    text = messages[candidate.message]["text"]
    left = normalize(text[max(0, candidate.start - 160):candidate.start])
    right = normalize(text[candidate.end:candidate.end + 160])
    shape = normalize(candidate.text)
    before = TOKEN.findall(left)
    after = TOKEN.findall(right)
    values = {c.amount for c in candidates if c.amount is not None}
    amount = candidate.amount
    features = {
        "bias",
        f"category={row['vertical']}",
        f"shape={shape}",
        f"length={min(8, len(candidate.text) // 3)}",
        f"digits={sum(c.isdigit() for c in candidate.text)}",
        f"message_position={min(8, candidate.message)}",
        f"messages_after={min(8, len(messages) - candidate.message - 1)}",
        f"candidate_count={min(10, len(candidates))}",
        f"start={candidate.start == 0}",
        f"end={candidate.end == len(text)}",
        f"left_char={text[candidate.start - 1:candidate.start].lower() if candidate.start else '^'}",
        f"right_char={text[candidate.end:candidate.end + 1].lower() or '$'}",
        f"left_digit={candidate.start > 0 and text[candidate.start - 1].isdigit()}",
        f"right_digit={candidate.end < len(text) and text[candidate.end].isdigit()}",
        f"message_candidates={min(8, sum(c.message == candidate.message for c in candidates))}",
        f"last_numeric_message={candidate.message == max(c.message for c in candidates)}",
        f"first_numeric_message={candidate.message == min(c.message for c in candidates)}",
        f"has_unit={bool(re.search('[а-яёa-z₽$€]', candidate.text, re.I))}",
        f"has_space={' ' in candidate.text}",
        f"has_dot={'.' in candidate.text}",
        f"has_comma={',' in candidate.text}",
        f"ends_dot={candidate.text.endswith('.')}",
    }
    if amount is not None and math.isfinite(amount) and amount >= 0:
        features.update({
            f"amount_order={min(12, int(math.log10(max(1, amount))))}",
            f"max_amount={amount == max(values)}",
            f"min_amount={amount == min(values)}",
            f"round100={amount % 100 == 0}",
            f"round1000={amount % 1000 == 0}",
        })
    for distance, word in enumerate(reversed(before[-6:])):
        features.add(f"left{distance}={word}")
    for distance, word in enumerate(after[:6]):
        features.add(f"right{distance}={word}")
    for size in (2, 3):
        for side, words in (("left", before[-7:]), ("right", after[:7])):
            for i in range(len(words) - size + 1):
                features.add(f"{side}{size}={' '.join(words[i:i + size])}")
    local = left[-55:] + " @ " + right[:55]
    for size in (3, 4):
        for i in range(len(local) - size + 1):
            features.add(f"char{size}={local[i:i + size]}")
    for word in set(before + after):
        features.add(f"message_word={word}")
    for offset in (-1, 1):
        neighbor = candidate.message + offset
        if 0 <= neighbor < len(messages):
            message = messages[neighbor]
            role = "seller" if message["side"] else "buyer"
            for word in set(TOKEN.findall(normalize(message["text"][:350]))):
                features.add(f"neighbor{offset}_{role}={word}")
    for feature in list(features):
        if not feature.startswith(("char", "neighbor")):
            features.add(f"{row['vertical']}|{feature}")
    if semantic:
        from semantic_features import semantic_features
        features.update(semantic_features(row, candidate, candidates))
    return sorted({zlib.crc32(feature.encode()) % DIMENSION for feature in features})


class Encoded:
    def __init__(self, rows, semantic=False):
        self.rows = rows
        self.candidates = []
        self.row_ranges = []
        self.offsets = [0]
        self.flat = array("i")
        labels = []
        for row in rows:
            candidates = extract_candidates(row["messages"])
            start = len(self.candidates)
            for candidate in candidates:
                self.candidates.append(candidate)
                self.flat.extend(feature_ids(row, candidate, candidates, semantic=semantic))
                self.offsets.append(len(self.flat))
                labels.append(float(candidate.text == row.get("target", "NONE")))
            self.row_ranges.append((start, len(self.candidates)))
        self.labels = torch.tensor(labels, dtype=torch.float32)
        self.indices = torch.frombuffer(self.flat, dtype=torch.int32) if self.flat else torch.empty(0, dtype=torch.int32)
        self.offsets_tensor = torch.tensor(self.offsets, dtype=torch.int32)

    def batch(self, start, end, device):
        a, b = self.offsets[start], self.offsets[end]
        return (
            self.indices[a:b].to(device),
            (self.offsets_tensor[start:end] - a).to(device),
            self.labels[start:end].to(device),
        )

    def coverage(self):
        result = {}
        for vertical in VERTICALS:
            relevant = [(r, bounds) for r, bounds in zip(self.rows, self.row_ranges) if r["vertical"] == vertical]
            positive = sum(r.get("target", "NONE") != "NONE" for r, _ in relevant)
            covered = sum(r.get("target", "NONE") != "NONE" and any(
                c.text == r["target"] for c in self.candidates[a:b]
            ) for r, (a, b) in relevant)
            result[vertical] = {
                "rows": len(relevant), "positive": positive, "covered": covered,
                "oracle_f1": 2 * covered / (positive + covered) if positive + covered else 0,
            }
        return result


def dialog_weights(data):
    total = len(data.candidates)
    weights = torch.zeros(total, dtype=torch.float32)
    expected = 0
    for a, b in data.row_ranges:
        if not (0 <= a <= b <= total) or a != expected:
            raise ValueError("row_ranges must be continuous and non-overlapping")
        if b > a:
            weights[a:b] = 1.0 / (b - a)
        expected = b
    if expected != total:
        raise ValueError("row_ranges must cover all candidates")
    if total:
        weights = weights / weights.mean()
    return weights


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = nn.EmbeddingBag(DIMENSION, 1, mode="sum")
        nn.init.zeros_(self.weights.weight)

    def forward(self, indices, offsets):
        return self.weights(indices, offsets).flatten()


def candidate_scores(model, data, device):
    model.eval()
    scores = []
    with torch.no_grad():
        for start in range(0, len(data.candidates), 1024):
            indices, offsets, _ = data.batch(start, min(start + 1024, len(data.candidates)), device)
            scores.extend(model(indices, offsets).sigmoid().cpu().tolist())
    return scores


def best_candidates(data, scores):
    result = []
    for row, (a, b) in zip(data.rows, data.row_ranges):
        if a == b:
            result.append((row, 0.0, "NONE"))
        else:
            best = max(range(a, b), key=lambda i: scores[i])
            result.append((row, scores[best], data.candidates[best].text))
    return result


def tune_thresholds(best):
    thresholds = {}
    for vertical in VERTICALS:
        items = sorted((x for x in best if x[0]["vertical"] == vertical and x[2] != "NONE"),
                       key=lambda x: -x[1])
        target_count = sum(r["target"] != "NONE" for r, _, _ in best if r["vertical"] == vertical)
        correct = predicted = 0
        best_f1 = 0.0
        threshold = 1.1
        i = 0
        while i < len(items):
            score = items[i][1]
            while i < len(items) and items[i][1] == score:
                row, _, text = items[i]
                predicted += 1
                correct += text == row["target"]
                i += 1
            f1 = 2 * correct / (predicted + target_count) if predicted + target_count else 0
            if f1 > best_f1:
                best_f1, threshold = f1, score
        thresholds[vertical] = threshold
    return thresholds


def evaluate(best, thresholds):
    result = {}
    for vertical in VERTICALS:
        counts = Counter()
        for row, score, text in best:
            if row["vertical"] != vertical:
                continue
            target = row["target"]
            prediction = text if text != "NONE" and score >= thresholds[vertical] else "NONE"
            counts["T"] += target != "NONE"
            counts["P"] += prediction != "NONE"
            counts["C"] += prediction != "NONE" and prediction == target
        p, t, c = counts["P"], counts["T"], counts["C"]
        result[vertical] = {**dict(counts), "f1": 2 * c / (p + t) if p + t else 0}
    result["macro_f1"] = sum(result[v]["f1"] for v in VERTICALS) / 4
    return result


def write_predictions(path, best, thresholds):
    identifiers = [row["chat_id"] for row, _, _ in best]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Duplicate output identifiers")
    with open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["chat_id", "target_price"])
        for row, score, text in best:
            writer.writerow([row["chat_id"], text if text != "NONE" and score >= thresholds[row["vertical"]] else "NONE"])
    with open(path, encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        if reader.fieldnames != ["chat_id", "target_price"]:
            raise ValueError("Invalid output header")
    if [r["chat_id"] for r in rows] != identifiers:
        raise ValueError("Output identifiers changed during CSV serialization")
    if not all(r["target_price"] for r in rows):
        raise ValueError("Empty output price")


def error_cause(target, selected, available):
    if target == "NONE":
        return "false_positive"
    if target not in available:
        return "candidate_missing"
    if selected != target:
        return "wrong_candidate"
    return "rejected_correct"


def write_errors(path, data, best, thresholds):
    breakdown = {v: Counter() for v in VERTICALS}
    with open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["chat_id", "vertical", "target", "prediction", "score", "kind", "buyer"])
        for (row, score, text), (a, b) in zip(best, data.row_ranges):
            prediction = text if text != "NONE" and score >= thresholds[row["vertical"]] else "NONE"
            if prediction == row["target"]:
                continue
            available = {c.text for c in data.candidates[a:b]}
            kind = error_cause(row["target"], text, available)
            breakdown[row["vertical"]][kind] += 1
            buyer = " | ".join(m["text"] for m in row["messages"] if not m["side"])
            writer.writerow([row["chat_id"], row["vertical"], row["target"], prediction, score, kind, buyer])
    return {v: dict(counts) for v, counts in breakdown.items()}


def candidate_loss(logits, labels, weights=None):
    if weights is None:
        return nn.functional.binary_cross_entropy_with_logits(logits, labels)
    if weights.shape != logits.shape:
        raise ValueError("weights must match logits shape")
    per_candidate = nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    return (per_candidate * weights).mean()


def fit_model(fit, tune, epochs, device, select_epoch, learning_rate, dialog_weighting=False):
    model = Model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.03)
    best_f1, checkpoint, history = -1.0, None, []
    weights = dialog_weights(fit).to(device) if dialog_weighting else None
    batches = list(range(0, len(fit.candidates), 512))
    rng = random.Random(731)
    for epoch in range(1, epochs + 1):
        model.train()
        rng.shuffle(batches)
        loss_sum = 0.0
        for start in batches:
            end = min(start + 512, len(fit.candidates))
            indices, offsets, labels = fit.batch(start, end, device)
            optimizer.zero_grad()
            loss = candidate_loss(model(indices, offsets), labels, None if weights is None else weights[start:end])
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * (end - start)
        best = best_candidates(tune, candidate_scores(model, tune, device))
        thresholds = tune_thresholds(best)
        metrics = evaluate(best, thresholds)
        entry = {"epoch": epoch, "loss": loss_sum / max(1, len(fit.candidates)), "tune": metrics}
        history.append(entry)
        print(json.dumps(entry), flush=True)
        if (select_epoch and metrics["macro_f1"] > best_f1) or (not select_epoch and epoch == epochs):
            best_f1 = metrics["macro_f1"]
            checkpoint = {
                "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "thresholds": thresholds, "epochs": epoch, "tune": metrics,
            }
    return checkpoint, history


def run(args):
    torch.manual_seed(731)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    rows = load_rows("train.csv")
    excluded = load_rows("val.csv") if args.final else []
    rows, cleaning = clean_train(rows, excluded)
    splits = partition(rows)
    fit_rows = splits["fit"] + splits["control"] if args.final else splits["fit"]
    print(json.dumps({"device": str(device), "cleaning": cleaning,
                      "split_rows": {k: len(v) for k, v in splits.items()}}, ensure_ascii=False), flush=True)
    fit = Encoded(fit_rows)
    tune = Encoded(splits["tune"])
    print(json.dumps({"fit_candidates": len(fit.candidates), "tune_candidates": len(tune.candidates),
                      "fit_coverage": fit.coverage(), "tune_coverage": tune.coverage()}), flush=True)
    checkpoint, history = fit_model(fit, tune, args.epochs, device, not args.final, args.learning_rate)
    torch.save(checkpoint, output / "model.pt")
    model = Model().to(device)
    model.load_state_dict(checkpoint["state_dict"])
    report = {
        "seed": 731, "cleaning": cleaning, "selected_epoch": checkpoint["epochs"],
        "thresholds": checkpoint["thresholds"], "tune": checkpoint["tune"], "history": history,
        "fit_coverage": fit.coverage(), "tune_coverage": tune.coverage(),
        "torch_version": str(torch.__version__), "device": str(device), "feature_dimension": DIMENSION,
        "learning_rate": args.learning_rate,
        "split_rows": {k: len(v) for k, v in splits.items()},
        "source_sha256": {name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
                          for name in ("baseline.py", "candidates.py")},
        "data_sha256": {"train.csv": hashlib.sha256(Path("train.csv").read_bytes()).hexdigest()},
    }
    evaluation_rows = excluded if args.final else splits["control"]
    evaluation = Encoded(evaluation_rows)
    best = best_candidates(evaluation, candidate_scores(model, evaluation, device))
    label = "val" if args.final else "control"
    report[label] = evaluate(best, checkpoint["thresholds"])
    report[f"{label}_coverage"] = evaluation.coverage()
    write_predictions(output / f"{label}_predictions.csv", best, checkpoint["thresholds"])
    report[f"{label}_errors"] = write_errors(output / f"{label}_errors.csv", evaluation, best, checkpoint["thresholds"])
    if args.final:
        test = Encoded(load_rows("test.csv"))
        test_best = best_candidates(test, candidate_scores(model, test, device))
        write_predictions(output / "answer.csv", test_best, checkpoint["thresholds"])
        report["test_rows"] = len(test.rows)
        report["test_positive"] = dict(Counter(r["vertical"] for r, score, text in test_best
                                               if text != "NONE" and score >= checkpoint["thresholds"][r["vertical"]]))
        for name in ("val.csv", "test.csv"):
            report["data_sha256"][name] = hashlib.sha256(Path(name).read_bytes()).hexdigest()
    report["elapsed_seconds"] = round(time.monotonic() - started, 2)
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({label: report[label], "selected_epoch": checkpoint["epochs"],
                      "elapsed_seconds": report["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--output", default="artifacts/internal")
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive")
    run(args)
