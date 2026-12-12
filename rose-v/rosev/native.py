"""Compile C to a shared library with the system compiler (gcc or clang)."""
import ctypes as C
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

_DIR = Path(tempfile.mkdtemp(prefix="rosev-"))


def build(source):
    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        raise RuntimeError("no C compiler found (install gcc or clang)")
    stem = _DIR / hashlib.sha256(source.encode()).hexdigest()[:16]
    lib = stem.with_suffix(".so")
    if not lib.exists():
        stem.with_suffix(".c").write_text(source)
        base = [cc, "-O3", "-ffp-contract=off", "-fPIC", "-shared", "-o", str(lib),
                str(stem.with_suffix(".c")), "-lm"]
        for extra in (["-march=native", "-fopenmp"], []):  # fall back for plain toolchains
            result = subprocess.run(base + extra, capture_output=True, text=True)
            if result.returncode == 0:
                break
        else:
            raise RuntimeError(result.stderr)
    return C.CDLL(str(lib))
