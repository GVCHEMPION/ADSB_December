import io
import sys
import tokenize
from pathlib import Path


def main():
    failures = []
    for path in Path(".").glob("*.py"):
        tokens = tokenize.generate_tokens(io.StringIO(path.read_text(encoding="utf-8-sig")).readline)
        for token in tokens:
            if token.type == tokenize.COMMENT:
                failures.append(f"{path}:{token.start[0]}")
    if failures:
        print("\n".join(failures))
        return 1
    print("No Python comments found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
