# How the converted files are made

`make.py` makes each file marked ✱ in the list from the file its maker has published. Nothing is trained, and no word piece, rule or setting of a model is changed (TheWhisper has 582 word pieces of its own in the place of rare ones, and keeps them): its numbers are written in the order the engine wants, and rounded.

```bash
python3.12 -m venv venv && venv/bin/pip install -r requirements.txt
venv/bin/python make.py --list
venv/bin/python make.py buzz-afrikaans
venv/bin/python make.py --prove
```

It needs Python 3.12, a C and C++ compiler and `curl`. A maker's file has 0.5 to 6.2 GB and is deleted afterwards (`--keep` keeps it); with `--web` it is read over the web in pieces and never lies on the disk.

- **`recipes.json`** says for each file where the maker's file lies (repository, commit, SHA-256), what is changed, what comes out (size, SHA-256), the licence and the names. A file with another checksum is refused.
- **The rounding** is the engine's own code: the files of ggml in the package `transcribe-cpp-sys` 0.6.0. `--prove` rounds NVIDIA's parakeet-tdt_ctc-110m and compares it with the 4-bit file that the engine's maker has published: all 61,105,816 rounded bytes are the same.
- **How finely** each matrix is rounded is read from a file of the engine's maker with the same shape.
- The checksums were made on an Apple chip with Apple clang 21. Another compiler may round about one number in 2,000 to its other neighbour. Such a file is as good, but its checksum is another one, and `make.py` says so.

`make.py`, `tools` and `recipes.json` are under the MIT licence (`LICENSE`). The models are not: each keeps the licence of its maker.
