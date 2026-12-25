# The addition for the Koyal files

`koyal-kannada-120m-Q4_K_M.gguf`, `koyal-malayalam-120m-Q4_K_M.gguf` and `koyal-telugu-120m-Q8_0.gguf` are Conformers of the older kind: they halve the sound twice before the network reads it. transcribe.cpp 0.6.0 knows only the newer way and refuses them. `striding-for-0.6.0.patch` teaches it the older one. All other files are read as before.

```bash
git clone --branch v0.6.0 https://github.com/handy-computer/transcribe.cpp
cd transcribe.cpp
git apply striding-for-0.6.0.patch
```

**Whose work it is.** Kavya Manohar of Adalat AI, the maker of Koyal, wrote it and offered it in [pull request 309](https://github.com/handy-computer/transcribe.cpp/pull/309). This is its first commit, brought to version 0.6.0, with two tests added. transcribe.cpp is under the MIT licence, and so is this patch.

**What was tried.** The engine's own 68 tests that need no model pass. Four Koyal models, read with this engine and with their maker's own ONNX files, make the same number of mistakes, but for 0.3 words in 100.
