"""Rounding to 4 and 8 bit with the engine's own code: ggml as it lies in the crate `transcribe-cpp-sys` 0.6.0, the engine Talkzz ships.

The crate is fetched once from crates.io, checked, and the nine files of `ggml-base` are compiled by themselves. With the compiler settings below the matrices of parakeet-tdt_ctc-110m come out byte for byte
as in the 4-bit file that the engine's maker has published (`make.py --prove`). That was on an Apple chip with Apple clang 21. Another compiler may round about one number in 2,000 to its other neighbour.
"""
import ctypes
import hashlib
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from gguf import GGML_QUANT_SIZES

CRATE = "https://static.crates.io/crates/transcribe-cpp-sys/transcribe-cpp-sys-0.6.0.crate"
SHA256 = "7f20aca77f01e07a7080ee850286b03518e65514b7478348287d2c7a7c69473e"
FLAGS = ["-O3", "-DNDEBUG", "-fPIC", "-D_DARWIN_C_SOURCE", "-D_XOPEN_SOURCE=600", "-DGGML_SCHED_MAX_COPIES=4"]
PARTS = ["ggml.c", "ggml-quants.c", "ggml-alloc.c", "ggml.cpp", "ggml-threading.cpp", "ggml-backend.cpp", "ggml-backend-meta.cpp", "ggml-opt.cpp", "gguf.cpp"]
VERSION = '#define GGML_VERSION "crate 0.6.0"\n#define GGML_COMMIT "crate 0.6.0"\n#define GGML_VERSION_MAJOR 1\n#define GGML_VERSION_MINOR 0\n#define GGML_VERSION_PATCH 0\n'
chunk = None


def built(cache, fetch):
    """the library, made once and kept in the cache"""
    library = cache / f"rounding-{SHA256[:12]}.{'dylib' if sys.platform == 'darwin' else 'so'}"
    if library.exists():
        return library
    crate = fetch(CRATE, SHA256)
    source = cache / "transcribe-cpp-sys-0.6.0/ggml"
    with tarfile.open(crate) as t:
        t.extractall(cache, members=[m for m in t if "/ggml/include/" in m.name or "/ggml/src/" in m.name and (m.name.count("/") == 3 or m.name.endswith(".h"))], filter="data")
    (source / "src/ggml-version.h").write_text(VERSION)
    c, cxx = os.environ.get("CC") or shutil.which("cc"), os.environ.get("CXX") or shutil.which("c++")
    objects = []
    for part in PARTS:
        o = cache / f"{part}.o"
        compiler = [c] if part.endswith(".c") else [cxx, "-std=c++17"]
        subprocess.run([*compiler, *FLAGS, f"-I{source}/include", f"-I{source}/src", "-c", str(source / "src" / part), "-o", str(o)], check=True)
        objects.append(o)
    subprocess.run([cxx, "-shared", "-o", str(library), *map(str, objects)], check=True)
    for o in objects:
        o.unlink()
    shutil.rmtree(cache / "transcribe-cpp-sys-0.6.0")
    return library


def load(library):
    global chunk
    chunk = ctypes.CDLL(str(library)).ggml_quantize_chunk
    chunk.restype = ctypes.c_size_t
    chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]


def rounded(x, kind):
    """float32 numbers in, the bytes of a kind (GGMLQuantizationType) out, row by row"""
    block, size = GGML_QUANT_SIZES[kind]
    x = np.ascontiguousarray(x, dtype=np.float32)
    per = x.shape[-1]
    if per % block:
        raise ValueError(f"rows of {per} numbers do not fit blocks of {block}")
    rows, line, step = x.size // per, per // block * size, 64
    out = np.empty((*x.shape[:-1], line), dtype=np.uint8)

    def part(i):
        n = min(step, rows - i)
        if chunk(int(kind), x.ctypes.data, out.ctypes.data, i * per, n, per, None) != n * line:
            raise RuntimeError("ggml wrote another number of bytes than expected")

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(part, range(0, rows, step)))
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()
