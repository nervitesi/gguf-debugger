# Se tutti i pesi di Qwen valgono 1

**Il modello perde la capacità di scegliere tra i token.** Con tutti i punteggi uguali e finiti, chiedere «a parità scegli il primo» o «scegli il secondo» non cambia le probabilità. Su questa configurazione c'è anche un limite numerico quando Metal elabora molti token insieme.

[Rapporto E2](README.md) · [Misure con pesi uniformi](ones.json) · [Controllo della precisione](precision.json) · [Diario](journal.md)

## Un esempio con tre numeri

Immagina che alla fine del calcolo il modello abbia ricavato lo stato `[2, −1, 4]`. L'ultimo strato confronta quello stato con una riga di pesi per ogni parola o frammento di parola. Ecco un esempio inventato con due soli token.

| Token | Pesi diversi | Punteggio | Pesi tutti a 1 | Punteggio |
|---|---|---:|---|---:|
| `<` | [1, 0, 0] | 2 | [1, 1, 1] | 5 |
| `<=` | [0, 0, 1] | 4 | [1, 1, 1] | 5 |

Con le righe uguali il risultato per ogni token è la stessa somma. Cambiando la domanda la somma può cambiare, il pareggio rimane. Con tutti i pesi del modello a 1 si perde anche la distinzione iniziale fra i token, perché le righe degli embedding sono uguali. Le posizioni e le maschere del Transformer continuano a esistere.

La [softmax](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Softmax.html) dà la stessa probabilità a ogni voce se i punteggi sono uguali e finiti. Calcolata sui **151.936** indici di V134, senza filtri, vale **1 / 151.936 ≈ 0,000658%** per indice. Campionando così si ottiene rumore. Il nostro [selettore greedy](../../native/e2.cpp) conserva il primo massimo, quindi qui vince sempre l'ID 0. Altri motori possono risolvere la parità o filtrare i token in modo diverso.

## Cosa ho misurato su V134

Ho preso due richieste opposte e un controllo aritmetico dai dati già usati per il fit. In tutto sono 16 posizioni a prefisso fissato. Le copie provvisorie conservano il tokenizer. V134 è il derivato con matrice finale separata. Il conteggio considera gli scalari effettivamente scritti nei 291 tensori, compresi bias e scale di normalizzazione. Le copie sono state eliminate e l'impronta SHA-256 di V134 è stata ricontrollata.

| Intervento | CPU | Metal sul Mac della prova |
|---|---|---|
| Nessun cambiamento | Punteggi distinti | Punteggi distinti |
| A e B della sola LoRA a 1, 3.584 valori | Punteggi distinti | Punteggi distinti |
| Solo `output.weight` a 1, 136.134.656 valori | Pareggio a tutti i 16 passi | Pareggio a tutti i 16 passi |
| Tutti i 630.167.424 valori a 1 | Pareggio a tutti i 16 passi. Ultimo punteggio 896 per ciascuna voce | Il primo prompt intero produce valori non finiti. Prova interrotta |
| Tutti a 1 con file interamente F32 | Stesso esito su CPU | Stesso problema con il primo prompt |

Mettendo a 1 solo la LoRA di rango 2 e scala effettiva 1, le due righe di A diventano identiche e le due colonne di B anche. La modifica ha rango 1 e aggiunge a ogni coordinata lo stesso valore `2 × somma(x)`. Il contributo del modello preesistente rimane. Nelle prime due richieste vince l'ID 897 a tutti i passi, pur con punteggi diversi tra token. Un vocabolario differenziato da solo non garantisce risposte corrette.

## Perché il risultato su Metal dipende dal numero di token

Ho ripetuto **lo stesso input di 62 token** su Apple M1 Max con il primo gruppo di N token elaborato insieme e i restanti dati uno per volta in ordine. Il test salva l'intero vettore dei punteggi dopo il primo gruppo e dopo ogni token successivo. Il numero di osservazioni per riga è quindi 63 − N. Sono stati controllati gli ID, l'utilizzo effettivo del dispositivo e lo stato dei punteggi con osservazione accesa e spenta.

| Token iniziali N | Punteggi finiti e uniformi con tracing | Senza tracing |
|---|---:|---:|
| 1 | 62/62 | 62/62 |
| 8 | 55/55 | 55/55 |
| 9 | 54/54 | 54/54 |
| 16 | 47/47 | 47/47 |
| 17 | 0/46 | 0/46 |
| 62 | 0/1 | 0/1 |

Con 62 token in un unico gruppo ho misurato questi valori nella prima rete feed-forward.

```text
ffn_gate-0        896  ── SiLU ─┐
                                × ── 802.816 ── proiezione su 896 coordinate
ffn_up-0          896  ─────────┘                       │
                                     CPU                3.904.897.024
                                     Metal              +∞ o −∞ in 55.552 celle
```

La traccia conta gli infiniti senza registrarne il segno. Su CPU il risultato è esattamente 4.864 × 802.816. Su Metal l'ultimo vettore normalizzato contiene valori indefiniti (NaN). A quel punto non c'è una probabilità valida. Con N = 17 ci sono 17 × 896 infiniti nella prima proiezione in uscita, poi la storia di calcolo è già alterata. Un nuovo passaggio dagli stessi token con N = 16 rimane finito.

La revisione di llama.cpp in uso prevede [un percorso per matrici con poche righe, fino a 16](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-metal/ggml-metal-common.cpp#L50-L155). Con più righe può scegliere [un prodotto matriciale con operandi interni a 16 bit](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-metal/kernels/mul_mm.metal#L664-L665) anche quando il file usa F32. Il [massimo finito di FP16](https://developer.nvidia.com/blog/mixed-precision-training-deep-neural-networks/) è 65.504.

Per controllare questa spiegazione ho riscritto solo le 24 matrici `ffn_up.weight` di un'altra copia a 1 e ripetuto l'intero prompt in un gruppo. Con fattore 20/256 l'uscita di SwiGLU vale 62.720 e il calcolo resta finito su entrambi i dispositivi. Con 21/256 vale 65.856 e fallisce solo su Metal. I risultati sono coerenti con una conversione intermedia a precisione ridotta. La traccia osserva i tensori ai lati della proiezione e lascia aperta l'identificazione dell'esatta istruzione del kernel. La soglia di 16 token riguarda questa combinazione di software, dimensioni e hardware.

## Conseguenza per il debugger

Un buon controllo distingue tre condizioni. Un valore elevato può essere finito e informativo. Una riga di valori finiti può essere uniforme e non distinguere niente. Con infiniti o NaN occorre fermare l'interpretazione prima di scegliere un token. La domanda utile per E2 è quali **differenze** fra due stati cambiano la scelta e quali si possono riprodurre in modo selettivo.

Il [primo esperimento](ones.py) e il [controllo successivo](precision.py) sono separati dal confronto delle LoRA. Le misure si verificano senza rete né modelli con `python3 -B -S -m research.e2.closure` dalla radice. Chi possiede il GGUF V134 e la stessa build con Metal può ripetere il secondo usando `python3 -m research.e2.precision --out prova-locale.json` in un ambiente con NumPy e un nome di file libero.
