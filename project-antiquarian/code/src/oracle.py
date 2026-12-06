"""Load the pinned upstream gguf-py reader/decoder as an independent oracle.

Only constants.py, lazy.py, quants.py and gguf_reader.py are imported, from the
staged, unmodified upstream files. A bare package object is registered so that
gguf/__init__.py (which pulls in writer, vocab, metadata and their third-party
dependencies) is never executed.
"""
import importlib, os, sys, types

GGUF_PY = os.path.join(
    os.environ.get("A1_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))),
    "staging", "ref-src", "gguf-py-7258196bf3df9cd7d78e8a00111f5412cf8c55da", "gguf")


def load():
    if "gguf.quants" in sys.modules:
        return sys.modules["gguf.quants"], sys.modules["gguf.gguf_reader"]
    pkg = types.ModuleType("gguf")
    pkg.__path__ = [GGUF_PY]
    sys.modules["gguf"] = pkg
    q = importlib.import_module("gguf.quants")
    r = importlib.import_module("gguf.gguf_reader")
    return q, r
