import io
import sys
import tokenize
from pathlib import Path


def main():
    failures = []
    roots = [p for p in (Path("src"), Path("tests")) if p.is_dir()] or [Path(".")]
    for root in roots:
        for path in sorted(root.rglob("*.py")):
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
