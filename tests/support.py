import importlib
import importlib.util
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for folder in ("src", "web"):
    sys.path.insert(0, str(ROOT / folder))


def require(*names):
    missing = [n for n in names if importlib.util.find_spec(n) is None]
    if missing:
        raise unittest.SkipTest("missing dependency: " + ", ".join(missing))


def load(name, stubs=()):
    fakes = {s: mock.MagicMock() for s in stubs}
    with mock.patch.dict(sys.modules, fakes):
        sys.modules.pop(name, None)
        return importlib.import_module(name)


def read_web(name):
    return json.loads((ROOT / "web" / name).read_text(encoding="utf-8"))
