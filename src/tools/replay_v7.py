from pathlib import Path
from tempfile import TemporaryDirectory

from baseline import load_rows
from chain_final import write_answer
from round2 import digest
from seven_overlay import overlay
from seven_risk_candidate import combine
from v5_final import checked, require
from validate_submission import validate


ANSWER_SHA256 = "8b16a998109500f08e0a999973057d1c00eb9bf64a8e944a6cb5e31364ae1515"


def main():
    require(digest("test.csv") == "65e360217585efa520e1ac7959b6d2a3fab107ea40c38950f76c11f5089b3d4c",
            "Test input changed")
    rows = load_rows("test.csv")
    base = checked("artifacts/submission_v6_verify_all/scores.json",
                   "5ef6ea2e1a7cc04f6da01d7a09e97a32c047fa84bc1592de1c982e34b03344fa")
    union = checked("artifacts/submission_v7_union/scores.json",
                    "c0121f2e600118b980d143404ba5f018f736b5af66a0927c1e068e2210d08c86")
    require(base["order"] == union["order"] == [r["chat_id"] for r in rows], "Order drift")
    texts = combine(rows, base, overlay(rows, base, union))
    path = Path("artifacts/replay_v7/answer.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        candidate = Path(tmp) / "answer.csv"
        write_answer(candidate, rows, texts)
        report = validate("test.csv", candidate)
        require(report["sha256"] == ANSWER_SHA256, "Final answer drift")
        if path.exists():
            require(digest(path) == ANSWER_SHA256, f"Unexpected existing file: {path}")
        else:
            with path.open("xb") as stream:
                stream.write(candidate.read_bytes())
    print(report)


if __name__ == "__main__":
    main()
