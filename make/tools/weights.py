"""The numbers of a model out of the files its maker publishes, without torch and without NeMo.

  Safe(path)       model.safetensors
  Torch(file)      a .bin or .ckpt that torch has written
  Nemo(path)       a .nemo file: the settings, the word pieces and the weights
  opened(paths)    a model in one or several files
All have names(), shape(name) and get(name), which gives float32.
"""
import io
import json
import pickle
import struct
import tarfile
import zipfile

import numpy as np

TYPES = {"F16": "<f2", "F32": "<f4", "F64": "<f8", "I64": "<i8", "I32": "<i4"}


def wide(raw, kind):
    """a bfloat16 is the upper half of a float32"""
    return (np.frombuffer(raw, dtype="<u2").astype("<u4") << 16).view("<f4") if kind == "BF16" else np.frombuffer(raw, dtype=TYPES[kind])


class Safe:
    def __init__(self, path):
        self.f = path if hasattr(path, "read") else open(path, "rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.head, self.start = json.loads(self.f.read(n)), 8 + n
        self.head.pop("__metadata__", None)

    def names(self):
        return list(self.head)

    def shape(self, name):
        return self.head[name]["shape"]

    def get(self, name):
        h = self.head[name]
        a, b = h["data_offsets"]
        self.f.seek(self.start + a)
        return wide(self.f.read(b - a), h["dtype"]).reshape(h["shape"]).astype("float32")


class Lazy:
    def __init__(self, storage, offset, size, stride):
        self.storage, self.offset, self.size, self.stride = storage, offset, tuple(size), tuple(stride)


class Table(dict):
    """an OrderedDict of the pickle; it may carry attributes"""


class Only(pickle.Unpickler):
    """What torch writes is a pickle, and an ordinary unpickler runs whatever such a file names. This one knows the few names a list of tensors needs, gives harmless stand-ins for them and refuses
    everything else, so no code out of the file can run."""
    KINDS = dict(FloatStorage="F32", HalfStorage="F16", BFloat16Storage="BF16", DoubleStorage="F64", LongStorage="I64", IntStorage="I32")

    def find_class(self, module, name):
        if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_parameter"):
            return (lambda s, off, size, stride, *_: Lazy(s, off, size, stride)) if name == "_rebuild_tensor_v2" else (lambda data, *_: data)
        if module == "torch" and name in self.KINDS:
            return self.KINDS[name]
        if (module, name) == ("collections", "OrderedDict"):
            return Table
        if (module, name) == ("torch._tensor", "_rebuild_from_type_v2"):
            return lambda make, kind, args, state: make(*args)
        if (module, name) in (("torch", "Tensor"), ("torch.nn.parameter", "Parameter")):
            return Lazy
        raise pickle.UnpicklingError(f"not let through: {module}.{name}")

    def persistent_load(self, x):
        return x[1], x[2]  # the kind of number and the name of the block


class Torch:
    def __init__(self, file):
        self.z = zipfile.ZipFile(file)
        pkl = next(n for n in self.z.namelist() if n.endswith("/data.pkl"))
        self.root = pkl[:-len("data.pkl")]
        x = Only(io.BytesIO(self.z.read(pkl))).load()
        self.t = {k: v for k, v in x.get("state_dict", x).items() if isinstance(v, Lazy)}

    def names(self):
        return list(self.t)

    def shape(self, name):
        return list(self.t[name].size)

    def get(self, name):
        t = self.t[name]
        kind, block = t.storage
        x = wide(self.z.read(f"{self.root}data/{block}"), kind)[t.offset:]
        return np.lib.stride_tricks.as_strided(x, t.size, [s * x.itemsize for s in t.stride]).astype("float32")


class Nemo(Torch):
    def __init__(self, path):
        self.tar = tarfile.open(fileobj=path, mode="r:") if hasattr(path, "read") else tarfile.open(path, mode="r:")
        self.files = {m.name.lstrip("./"): m for m in self.tar if m.isfile()}
        super().__init__(self.tar.extractfile(self.files[next(n for n in self.files if n.endswith("model_weights.ckpt"))]))

    def text(self, ending):
        """a file beside the weights, by the end of its name"""
        n = next((n for n in self.files if n.endswith(ending)), None)
        return self.tar.extractfile(self.files[n]).read() if n else None


class Many:
    """a model whose tensors lie in several files"""

    def __init__(self, parts):
        self.of = {n: p for p in parts for n in p.names()}

    def names(self):
        return list(self.of)

    def shape(self, name):
        return self.of[name].shape(name)

    def get(self, name):
        return self.of[name].get(name)


def opened(paths):
    """each path a file on the disk, or (name, open file)"""
    parts = [Safe(f) if str(name).endswith(".safetensors") else Torch(f) for name, f in (p if isinstance(p, tuple) else (p, p) for p in paths)]
    return parts[0] if len(parts) == 1 else Many(parts)


def pieces(raw):
    """[piece, score, kind] out of a SentencePiece model (protobuf, read by hand)"""
    def fields(b):
        i = 0

        def number():
            nonlocal i
            v = s = 0
            while True:
                c = b[i]
                i += 1
                v |= (c & 127) << s
                s += 7
                if c < 128:
                    return v
        while i < len(b):
            key = number()
            field, wire = key >> 3, key & 7
            if wire == 0:
                yield field, number()
            elif wire == 5:
                yield field, b[i:i + 4]
                i += 4
            elif wire == 1:
                yield field, b[i:i + 8]
                i += 8
            else:
                n = number()
                yield field, b[i:i + n]
                i += n
    out = []
    for field, v in fields(raw):
        if field == 1:
            d = dict(fields(v))
            out.append([d[1].decode("utf-8"), struct.unpack("<f", d[2])[0] if 2 in d else 0.0, d.get(3, 1)])
    return out
