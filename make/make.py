#!/usr/bin/env python3
"""Makes the speech model files that nobody else publishes in the form Talkzz needs, each from its maker's own file.

  python make.py koyal-hindi [more names]     makes them into out/ and compares size and SHA-256 with recipes.json
  python make.py --all
  python make.py --list
  python make.py --web <name>                 the maker's file is not laid on the disk but read over the web in pieces; that takes its size twice, once for the checksum
  python make.py --prove                      rounds NVIDIA's parakeet-tdt_ctc-110m and compares it, byte for byte, with the 4-bit file of the engine's maker

recipes.json says for every file where the maker's file lies (repository, commit, SHA-256), what is done to it, what comes out, under which licence, and which names have to be told.
Needs Python 3.12 with requirements.txt, a C compiler, and room for the maker's file (0.5 to 3.3 GB), which is deleted afterwards unless --keep is given. Nothing is trained and nothing is uploaded.
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "tools"))
import nemo
import rounding
import web
import whisper

from gguf import GGMLQuantizationType, GGUFReader

BOOK = json.loads((HERE / "recipes.json").read_text())
CACHE = pathlib.Path(os.environ.get("MODEL_CACHE", HERE / "cache"))


def fetch(url, sha256, first=None):
    """a file from the web, or only its first bytes; it counts only with the right checksum"""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{sha256[:12]}-{url.rsplit('/', 1)[-1]}"
    if not (f.exists() and (first or rounding.sha256(f) == sha256)):
        part = f.with_name(f.name + ".part")
        subprocess.run(["curl", "-fL", "--retry", "8", "--retry-all-errors", "--no-progress-meter", *(["-r", f"0-{first - 1}"] if first else ["-C", "-"]), "-o", str(part), url], check=True)
        got = rounding.sha256(part)
        if got != sha256:
            raise SystemExit(f"{url}\n  has the checksum {got}\n  wanted was       {sha256}")
        part.rename(f)
    return f


def at(source, name=None):
    return source.get("url") or f"https://huggingface.co/{source['repo']}/resolve/{source['commit']}/{name or source['path']}"


def base(name):
    """The head of a ready file: settings, names and kinds of the tensors. The rest of it is a hole on the disk and not a download."""
    b = BOOK["bases"][name]
    f = fetch(at(b), b["sha256_of_first"], b["first"])
    head = CACHE / f"{name}.head.gguf"
    head.write_bytes(f.read_bytes())
    os.truncate(head, b["bytes"])
    return head


def card(r):
    """what the file says about itself: the maker, the licence, the source, and what we have done"""
    s = r["source"]

    def write(w):
        w.add_name(r["model"])
        w.add_author(r["maker"])
        w.add_license(r["licence"]["id"])
        w.add_license_link(r["licence"]["link"])
        w.add_source_url(s.get("page") or f"https://huggingface.co/{s['repo']}/blob/{s['commit']}/{s['path']}")
        w.add_description(r["changed"])
        w.add_languages(r["languages"])
    return write


def beside(source, name):
    """a small file beside the maker's large one"""
    return subprocess.run(["curl", "-sfL", "--retry", "5", at(source, name)], check=True, capture_output=True).stdout


def inside(archive, name):
    """one file out of an archive, laid beside it"""
    f = archive.with_name(f"{archive.name}-{name.rsplit('/', 1)[-1]}")
    with f.open("wb") as o:
        subprocess.run(["tar", "-xOf", str(archive), name], stdout=o, check=True)
    return f


def notes(r, out):
    """what has to lie beside every copy: the names, the licence, what was changed, and the maker's own texts where the licence wants them"""
    s = r["source"]
    text = [r["file"], *r["names"], r["changed"], f"Licence: {r['licence']['link']}"] + [beside(s, x).decode() for x in s.get("texts", [])]
    (out / (r["file"] + ".txt")).write_text("\n\n".join(text).strip() + "\n")


def make(name, out, keep, over_the_web=False):
    r = dict(BOOK["files"][name], name=name)
    s, t = r["source"], time.time()
    print(f"{r['file']}: {r['model']} by {r['maker']}", flush=True)
    rounding.load(rounding.built(CACHE, fetch))
    parts = [(at(s, x["path"]), x) for x in [s, *s.get("more", [])]]
    if over_the_web and not s.get("inside"):
        for url, x in parts:
            if (got := web.sha256(url)) != x["sha256"]:
                raise SystemExit(f"{url}\n  has the checksum {got}\n  wanted was       {x['sha256']}")
        sources = [(x["path"], web.opened(url, x["bytes"])) for url, x in parts]
    else:
        sources = [fetch(url, x["sha256"]) for url, x in parts]
    if s.get("inside"):
        sources.insert(0, inside(sources[0], s["inside"]))
    out.mkdir(parents=True, exist_ok=True)
    part = out / (r["file"] + ".part")
    if (s.get("inside") or s["path"]).endswith(".nemo"):
        n = nemo.write(sources[0][1] if isinstance(sources[0], tuple) else str(sources[0]), base(r["base"]), str(part), r, card(r))
    else:
        n = whisper.write(sources, base(r["base"]), str(part), r, card(r), lambda x: beside(s, x))
    if not keep:
        for x in sources:
            if not isinstance(x, tuple):
                x.unlink()
    part.rename(out / r["file"])
    notes(r, out)
    size, sha = (out / r["file"]).stat().st_size, rounding.sha256(out / r["file"])
    fits = (size, sha) == (r["bytes"], r["sha256"])
    print(f"  {n} tensors, {size:,} bytes, {sha}, {time.time() - t:.0f} s: {'as in recipes.json' if fits else 'NOT as in recipes.json'}", flush=True)
    return fits


def prove():
    b = BOOK["prove"]
    rounding.load(rounding.built(CACHE, fetch))
    exact, small = (GGUFReader(fetch(at(b, b[k]["path"]), b[k]["sha256"])) for k in ("exact", "rounded"))
    exact, same, all_ = {t.name: t for t in exact.tensors}, 0, 0
    for t in small.tensors:
        if t.tensor_type in (GGMLQuantizationType.F32, GGMLQuantizationType.F16):
            continue
        x = exact[t.name].data.reshape([int(v) for v in t.shape][::-1])
        ours = rounding.rounded(x, t.tensor_type).reshape(-1)
        same += int((ours == t.data.reshape(-1)).sum())
        all_ += ours.size
    print(f"{same:,} of {all_:,} rounded bytes are the same as in the engine maker's own file")
    return same == all_


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("names", nargs="*")
    for flag in ("--all", "--list", "--prove", "--keep", "--web"):
        a.add_argument(flag, action="store_true")
    a.add_argument("--out", type=pathlib.Path, default=HERE / "out")
    a = a.parse_args()
    if a.list:
        for k, r in BOOK["files"].items():
            print(f"{k:20} {(r.get('bytes') or 0) / 1e6:7.0f} MB  {r['licence']['id']:14} {r['model']}, {r['maker']}{'  (not offered: ' + r['out'] + ')' if r.get('out') else ''}")
        raise SystemExit
    good = prove() if a.prove else True
    for name in [k for k, r in BOOK["files"].items() if not r.get("out")] if a.all else a.names:
        good &= make(name, a.out, a.keep, a.web)
    raise SystemExit(0 if good else 1)
