import hashlib
import re
from collections import Counter
from pathlib import Path


PAIR = re.compile(r'"([\w./-]+\.(?:py|md|txt))"\s*:\s*"([0-9a-f]{64})"')
LIMIT = 40 * 1024 * 1024


def sources():
    table = {}
    for base in (Path("."), Path("src"), Path("tests"), Path("docs")):
        if not base.is_dir():
            continue
        for path in base.glob("**/*"):
            if path.is_file() and path.suffix in {".py", ".md", ".txt"}:
                table.setdefault(path.name, path)
    return table


def main():
    files = sources()
    cache, drift = {}, Counter()
    clean = stale = 0
    for path in Path("artifacts").rglob("*.json"):
        if path.stat().st_size > LIMIT:
            continue
        seen = bad = 0
        for name, recorded in PAIR.findall(path.read_text(encoding="utf-8", errors="ignore")):
            source = files.get(Path(name).name)
            if source is None:
                continue
            seen += 1
            key = source.name
            if key not in cache:
                cache[key] = hashlib.sha256(source.read_bytes()).hexdigest()
            if cache[key] != recorded:
                bad += 1
                drift[key] += 1
        if seen:
            clean += bad == 0
            stale += bad > 0
    print("json with code hashes", clean + stale, "clean", clean, "stale", stale)
    for name, count in drift.most_common(10):
        print(f"{name}: {count}")


if __name__ == "__main__":
    main()
