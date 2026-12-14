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

## Segui una decisione di Qwen nel modello

La [diagnosi del primo scarto](research/firstdivergence/README.md) distingue cinque scelte iniziali, cinque operatori e sei arresti mancati fra 16 risposte non corrette. Tutte le 24 sequenze CPU/Metal coincidono e gli otto controlli passano. Modello invariato.

La [protezione tramite sensibilità causali](research/ternary3/README.md) completa 504 risposte native CPU/Metal. Le misure interne sono verificate, ma il ripristino causale perde un controllo e non corregge coppie di regole opposte. Nessun candidato promosso.

La [ricostruzione con covarianza](research/ternary2/README.md) completa 432 risposte native CPU/Metal. L’errore locale scende dal 57,44% al 46,96%, senza correggere coppie di regole opposte. La variante protetta conserva gli otto controlli originali. Nessun candidato promosso.

Il [prompt di ripresa](NEXT_STEPS_CODEX.txt) riassume i risultati e propone il prossimo confronto.

La [prova dei pesi ternari](research/ternary/README.md) ha completato 960 risposte CPU/Metal senza riaddestramento. Ripristinare 64 colonne selezionate dalle attivazioni riduce lo scarto locale ma perde risposte rispetto all’originale. La conversione di 168 matrici perde tutti i controlli. Nessun candidato promosso.

Il [rapporto E2](research/e2/README.md) segue la scelta fra `<` e `<=` nei 24 blocchi di Qwen. Una LoRA addestrata risolve 7 coppie su 32, quella calcolata dall'effetto di un esempio ne risolve 0. Su [120 nuove richieste](research/e2/lettura/README.md), il debugger con la LoRA addestrata rimane a 2 coppie su 24 per il numero più vicino a zero e passa da 0 a 10 su 12 per il più lontano. Nessuna promozione.

Scarica la [mappa interattiva](research/e2/mappa/qwen.html) e aprila in Chrome. Sono disponibili anche i [metodi di addestramento ed editing](research/e2/metodi.md) e il [controllo con tutti i pesi a 1](research/e2/uniforme.md). Per le verifiche offline bastano Python 3.11 o successivo e la libreria standard.

```sh
python3 -B -S -m research.e2.closure
python3 -B -S -m research.e2.lettura.audit
```

## Verifica la modifica dei pesi di Qwen

Il [rapporto E1](research/e1/README.md) segue una correzione dalle attivazioni al GGUF. Le due copie sperimentali, ciascuna provata su 40 richieste escluse dal proprio calcolo, superano 411 esempi su 864 contro i 470 di V134. Sui 261 passi con lo stesso input, il ricalcolo dalle attivazioni prevede ogni token scelto dal GGUF. Nessuna copia viene promossa.

Con Python 3.11 o successivo e la libreria standard puoi verificare i risultati pubblici senza scaricare il modello.

```sh
python3 -B -S -m research.e1.closure
python3 -B -S -m research.e1.contrast
```

## Verifica i risultati Fresh24 senza scaricare il modello

Sono disponibili le 96 risposte dei tre GGUF a pesi fissi. Su CPU e Metal V151 perde sei esempi rispetto a V134 e tre rispetto a V142, senza guadagnarne. Richiede anche più chiamate di decodifica. Il [rapporto](research/fresh24/README.md) riporta i confronti, i primi logits divergenti e i limiti della prova. Il [protocollo E1 aggiornato](research/e1-v2.md) e il [diario](research/2026-12-13-e1-fresh24.md) descrivono le due correzioni di E1.

Con Python 3.10 o successivo e la libreria standard puoi ricalcolare punteggi e verdetto dalle risposte pubblicate. Il controllo dei vettori completi di logits richiede anche NumPy e le tracce del laboratorio.

```sh
python3 -I -B research/fresh24/verify.py
python3 -B -m unittest discover -s tests -p 'test_fresh24_public.py'
```

## Limiti della distribuzione

Le verifiche mirate coprono 14 test del lettore, 13 della CLI e di MCP e 4 test nativi CPU. Metal richiede una prova separata. Alcuni test di ricerca richiedono tracce private o dati sperimentali esclusi dalla distribuzione. Evita di condividere tracce o modelli che contengono percorsi o dati personali. Le attribuzioni sono in [NOTICE](NOTICE).
