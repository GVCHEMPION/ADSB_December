import builtins
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
LAYERS = tuple(sorted(p for p in ROOT.iterdir() if p.is_dir() and p.name != "__pycache__"))
TESTS = ROOT.parent / "tests"
_INDEX = {}
_OPEN = builtins.open
_READ = Path.read_bytes


def locate(name):
    if name in _INDEX:
        return _INDEX[name]
    found = None
    for layer in (*LAYERS, TESTS):
        matches = sorted(layer.rglob(name))
        if matches:
            found = matches[0]
            break
    _INDEX[name] = found
    return found


def _open(file, *args, **kwargs):
    if isinstance(file, (str, bytes, os.PathLike)):
        target = file.decode() if isinstance(file, bytes) else os.fspath(file)
        if isinstance(target, str) and not os.path.isabs(target) and not os.path.exists(target):
            found = locate(target)
            if found is not None:
                return _OPEN(found, *args, **kwargs)
    return _OPEN(file, *args, **kwargs)


def _read_bytes(self):
    if not self.exists():
        found = locate(self.name)
        if found is not None:
            return _READ(found)
    return _READ(self)


def _read_text(self, encoding=None, errors=None):
    target = self if self.exists() else locate(self.name) or self
    with _OPEN(target, "r", encoding=encoding, errors=errors) as stream:
        return stream.read()


def install():
    for layer in LAYERS:
        if str(layer) not in sys.path:
            sys.path.append(str(layer))
    if TESTS.is_dir() and str(TESTS) not in sys.path:
        sys.path.append(str(TESTS))
    builtins.open = _open
    Path.read_bytes = _read_bytes
    Path.read_text = _read_text
