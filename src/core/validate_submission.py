import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def validate(test_path, answer_path):
    with open(test_path, encoding="utf-8-sig", newline="") as stream:
        test = list(csv.DictReader(stream))
    expected = {row["chat_id"]: row for row in test}
    if len(expected) != len(test):
        raise ValueError("Duplicate identifiers in test")
    with open(answer_path, encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["chat_id", "target_price"]:
            raise ValueError("Invalid submission header")
        answers = list(reader)
    if len(answers) != len(test):
        raise ValueError("Incorrect submission row count")
    actual = [row["chat_id"] for row in answers]
    if len(set(actual)) != len(actual) or set(actual) != set(expected):
        raise ValueError("Submission identifiers differ from test")
    positives = Counter()
    for row in answers:
        text = row["target_price"]
        if None in row or not text or text != text.strip():
            raise ValueError(f"Invalid price field for {row['chat_id']}")
        if text == "NONE":
            continue
        source = expected[row["chat_id"]]
        messages = json.loads(source["payload"])
        if not any(m["side"] is False and text in m["text"] for m in messages):
            raise ValueError(f"Price is not a buyer span for {row['chat_id']}")
        positives[source["vertical"]] += 1
    return {
        "rows": len(answers), "positive": dict(positives),
        "sha256": hashlib.sha256(Path(answer_path).read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", default="test.csv")
    parser.add_argument("--answer", default="answer.csv")
    args = parser.parse_args()
    print(json.dumps(validate(args.test, args.answer), ensure_ascii=False))
