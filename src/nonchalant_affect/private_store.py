"""Atomic per-user storage. A .dpapi file must never fall back to plaintext."""
import json
from pathlib import Path
import tempfile


def read(path: Path):
    raw = path.read_bytes()
    if path.suffix.lower() == ".dpapi":
        import win32crypt
        raw = win32crypt.CryptUnprotectData(raw, None, None, None, 1)[1]
    return json.loads(raw.decode("utf-8"))


def write(path: Path, value):
    raw = json.dumps(value, allow_nan=False).encode("utf-8")
    if path.suffix.lower() == ".dpapi":
        import win32crypt
        raw = win32crypt.CryptProtectData(raw, "Nonchalant", None, None, None, 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as fp:
        tmp = Path(fp.name)
        fp.write(raw)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
