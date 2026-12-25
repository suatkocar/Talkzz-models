"""A large file on the web, read in pieces and never laid on the disk (make.py --web)."""
import collections
import hashlib
import io
import os
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor

PIECE = 32 << 20
CURL = ["curl", "-sfL", "--retry", "8", "--retry-all-errors", *shlex.split(os.environ.get("CURL_OPTIONS", ""))]


class Web(io.RawIOBase):
    def __init__(self, url, size):
        self.url, self.size, self.at, self.pieces = url, size, 0, collections.OrderedDict()
        self.pool = ThreadPoolExecutor(2)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, to, how=io.SEEK_SET):
        self.at = to + (0 if how == io.SEEK_SET else self.at if how == io.SEEK_CUR else self.size)
        return self.at

    def ask(self, n):
        """the piece, or the promise of it; the last four stay"""
        if n not in self.pieces and n * PIECE < self.size:
            a, b = n * PIECE, min(self.size, (n + 1) * PIECE)
            self.pieces[n] = self.pool.submit(lambda: subprocess.run([*CURL, "-r", f"{a}-{b - 1}", self.url], check=True, capture_output=True).stdout)
            if len(self.pieces) > 4:
                self.pieces.popitem(last=False)
        return self.pieces.get(n)

    def readinto(self, b):
        if self.at >= self.size:
            return 0
        n, offset = divmod(self.at, PIECE)
        piece = self.ask(n)
        self.ask(n + 1)
        part = piece.result()[offset:offset + len(b)]
        b[:len(part)] = part
        self.at += len(part)
        return len(part)


def opened(url, size):
    return io.BufferedReader(Web(url, size), 1 << 20)


def sha256(url):
    """over all its bytes, while they pass by"""
    h = hashlib.sha256()
    with subprocess.Popen([*CURL, url], stdout=subprocess.PIPE) as p:
        while b := p.stdout.read(1 << 20):
            h.update(b)
    if p.returncode:
        raise SystemExit(f"{url}: curl ended with {p.returncode}")
    return h.hexdigest()
