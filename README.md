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

## Follow a Qwen decision through the model

The [first divergence diagnosis](research/firstdivergence/README.md) separates five initial choices, five operators and six missed stops among 16 unsuccessful answers. All 24 CPU/Metal sequences agree and all eight controls pass. The model is unchanged.

The [causal sensitivity study](research/ternary3/README.md) completed 504 native CPU/Metal responses. Internal measurements passed validation, while causal restoration lost one control and solved no opposite-rule pairs. No candidate was promoted.

The [covariance restoration study](research/ternary2/README.md) completed 432 native CPU/Metal responses. Local development error fell from 57.44% to 46.96%, with no correct opposite-rule pairs. The protected variant preserved all eight original controls. No candidate was promoted.

The [research handoff in Italian](NEXT_STEPS_CODEX.txt) summarizes the results and proposes the next comparison.

The [ternary study](research/ternary/README.md) completed 960 CPU/Metal responses without retraining. Restoring 64 activation-selected columns reduced local error but lost correct responses against the original. Ternarizing all 168 block matrices lost every control. No candidate was promoted.

The [E2 report in Italian](research/e2/README.md) follows the choice between `<` and `<=` through Qwen's 24 blocks. A trained LoRA solved 7 of 32 pairs. A direct fit to the effect of an example solved none. On [120 fresh requests](research/e2/lettura/README.md), adding the live readout to the trained LoRA left the nearest-to-zero score at 2 of 24 pairs and raised the farthest-from-zero score from 0 to 10 of 12. Neither model was promoted.

Download the [interactive map](research/e2/mappa/qwen.html) to open it offline in Chrome. See the [training and editing overview](research/e2/metodi.md) and [all-ones control](research/e2/uniforme.md). Both checks run with Python 3.11+ and the standard library.

```sh
python3 -B -S -m research.e2.closure
python3 -B -S -m research.e2.lettura.audit
```

## Check a Qwen weight edit offline

The [E1 report in Italian](research/e1/README.md) follows an edit from recorded activations to two working GGUF files. Each candidate faced 40 held-out prompts. Across both halves, the edits passed 411 of 864 examples, down from 470 for V134. The readout predicted every token selected by the exported models at the 261 steps with matching input histories. Neither candidate was promoted.

Use Python 3.11+ and the standard library to verify the published results without downloading model weights.

```sh
python3 -B -S -m research.e1.closure
python3 -B -S -m research.e1.contrast
```

## Recheck the Fresh24 results offline

All 96 responses from the three fixed GGUF models are available. On both CPU and Metal, V151 lost six examples against V134 and three against V142, gained none and used more decode calls. The [Italian report](research/fresh24/README.md) includes the paired comparison, first divergent logits and limitations. The [E1 protocol update](research/e1-v2.md) and [progress log](research/2026-12-13-e1-fresh24.md) describe the two separate E1 fixes.

With Python 3.10+ and the standard library, reproduce the scores and decision from the published replies. Checking the original full logits also requires NumPy and the lab traces.

```sh
python3 -I -B research/fresh24/verify.py
python3 -B -m unittest discover -s tests -p 'test_fresh24_public.py'
```

## Scope

The targeted checks cover 14 reader tests, 13 CLI/MCP tests and 4 native CPU tests. Metal has a separate test path. Some research tests require private traces or experimental data omitted from this distribution. Keep traces and model files private when they contain personal paths or inputs. See [NOTICE](NOTICE) for upstream credits.
