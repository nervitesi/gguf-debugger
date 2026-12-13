# GGUF Debugger 0.1.0

[English](README.md) · Python 3.10+ · [MIT](LICENSE)

Esamina un file GGUF prima di caricare il modello. Verifica dimensioni e posizioni dei tensori, leggi valori selezionati e confronta le attivazioni registrate. Il lettore statico usa solo la libreria standard di Python. La cattura nativa e MCP sono facoltativi.

## Esamina il campione da 152 byte

Esegui i comandi da questa cartella. Il campione sintetico contiene un solo tensore e consente di provare il lettore senza GPU e senza scaricare un modello.

```sh
python3 -m gguf_debugger inspect examples/demo_tensore.gguf
python3 -m gguf_debugger tensor examples/demo_tensore.gguf demo.weight --count 6
python3 -m unittest discover -s tests -p test_reader.py
```

Valori attesi per `demo.weight` → `[0.5, -1.0, 0.25, 0.125, 0.75, -0.5]`.

## Verifiche facoltative della CLI e di MCP

Usa un ambiente Python isolato. L’installazione può scaricare dipendenze.

```sh
python3 -m pip install '.[mcp]'
python3 -m unittest discover -s tests -p test_cli_mcp.py
```

## Cattura nativa su CPU

Servono CMake 3.20 o successivo, Git e un compilatore C++17. Imposta `LLAMA_CPP_DIR` sul percorso di una copia esterna di [llama.cpp](https://github.com/ggml-org/llama.cpp) al commit `171527522610996f5f0acf12334e185156ca8f44`.

```sh
cmake -S . -B build -DLLAMA_CPP_DIR="$LLAMA_CPP_DIR" -DGGML_METAL=OFF -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4 --target gguf-trace gguf-deferred-route-test gguf-capture-test gguf-postrouter-test gguf-live-guard-test
ctest --test-dir build --output-on-failure
```

## Limiti della distribuzione

Le verifiche mirate coprono 14 test del lettore, 13 della CLI e di MCP e 4 test nativi CPU. Metal richiede una prova separata. Alcuni test di ricerca richiedono tracce private o dati sperimentali esclusi dalla distribuzione. Evita di condividere tracce o modelli che contengono percorsi o dati personali. Le attribuzioni sono in [NOTICE](NOTICE).
