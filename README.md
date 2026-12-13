# GGUF Debugger 0.1.0

[Italiano](README.it.md) · Python 3.10+ · [MIT](LICENSE)

Inspect a GGUF file before loading a model. List tensor shapes and offsets, read selected values and compare captured activations. The static reader uses only the Python standard library. Native tracing and MCP are optional.

## Inspect the 152-byte example

Run from this directory. The synthetic file contains one tensor, so the example needs no model download or GPU.

```sh
python3 -m gguf_debugger inspect examples/demo_tensore.gguf
python3 -m gguf_debugger tensor examples/demo_tensore.gguf demo.weight --count 6
python3 -m unittest discover -s tests -p test_reader.py
```

Expected values for `demo.weight` → `[0.5, -1.0, 0.25, 0.125, 0.75, -0.5]`.

## Optional CLI and MCP checks

Use an isolated Python environment. Installation may download dependencies.

```sh
python3 -m pip install '.[mcp]'
python3 -m unittest discover -s tests -p test_cli_mcp.py
```

## Native CPU capture

Install CMake 3.20+, Git and a C++17 compiler. Set `LLAMA_CPP_DIR` to an external checkout of [llama.cpp](https://github.com/ggml-org/llama.cpp) at commit `171527522610996f5f0acf12334e185156ca8f44`.

```sh
cmake -S . -B build -DLLAMA_CPP_DIR="$LLAMA_CPP_DIR" -DGGML_METAL=OFF -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4 --target gguf-trace gguf-deferred-route-test gguf-capture-test gguf-postrouter-test gguf-live-guard-test
ctest --test-dir build --output-on-failure
```

## Scope

The targeted checks cover 14 reader tests, 13 CLI/MCP tests and 4 native CPU tests. Metal has a separate test path. Some research tests require private traces or experimental data omitted from this distribution. Keep traces and model files private when they contain personal paths or inputs. See [NOTICE](NOTICE) for upstream credits.
