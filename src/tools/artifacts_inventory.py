import re
from collections import defaultdict
from pathlib import Path


ROOTS = [Path("src"), Path("tests")]
PATTERN = re.compile(r"""["']((?:artifacts/)[^"']+)["']""")


def main():
    refs = defaultdict(set)
    for root in ROOTS:
        for module in sorted(root.rglob("*.py")):
            for hit in PATTERN.findall(module.read_text(encoding="utf-8")):
                refs[module.relative_to(root).as_posix()].add(hit)
    missing, present = [], []
    for module, paths in sorted(refs.items()):
        for path in sorted(paths):
            family = Path(*Path(path).parts[:2])
            (present if Path(path).exists() or family.exists() else missing).append((module, path))
    print("modules", len(refs), "refs", len(present) + len(missing),
          "present", len(present), "missing", len(missing))
    for module, path in missing:
        print("MISSING", module, path)


if __name__ == "__main__":
    main()
