# E2 · Dove Qwen sceglie fra due regole opposte

**Riusciamo a leggere un segnale utile nel blocco 14.** Una piccola LoRA addestrata aiuta Qwen a scrivere il codice. Nella prova principale risolve 7 coppie su 32. La LoRA ricavata direttamente dall'effetto di un esempio nel prompt ne risolve 0. Si può invece ricostruire con notevole precisione un adattatore già funzionante osservandolo dall'interno. La prova aggiuntiva con il debugger è raccontata [separatamente](lettura/README.md).

[Apri la mappa interattiva](mappa/qwen.html) · [Due disegni del modello](illustrazione.md) · [Metodi di addestramento ed editing](metodi.md) · [Cosa succede con tutti i pesi a 1](uniforme.md) · [Diario](journal.md)

## Il problema in una riga di Python

Per `a = 3` e `b = −3` le distanze da zero sono uguali. Chiedendo di preferire il primo argomento ci aspettiamo 3. Con la stessa domanda e precedenza al secondo ci aspettiamo −3. A parità di ordine del confronto basta cambiare un carattere.

```python
def primo(a, b):
    return a if abs(a) <= abs(b) else b

def secondo(a, b):
    return a if abs(a) < abs(b) else b
```

La metrica principale conta una coppia solo quando **entrambe** le funzioni completate liberamente terminano e superano tutti i 169 ingressi, compreso il tipo restituito. L'[interprete limitato](score.py) analizza l'albero sintattico senza eseguire il codice generato. Sono ammessi programmi equivalenti nella sintassi supportata. Un'espressione fuori dal sottoinsieme, una risposta troncata o testo estraneo possono costare la prova anche con il confronto corretto.

## Il confronto principale

Qwen2.5-Coder 0,5B Instruct e V134 sono due GGUF diversi. V134 ha una matrice di uscita separata e una modifica a `blk.23.ffn_down.weight`. È la base congelata di entrambi gli adattatori. Il [protocollo](protocol.md) e le [impronte dei dati](registration.json) precedono la raccolta. Gli insiemi sono disgiunti per nomi e formulazioni, con 112 richieste per calcolare i pesi, 40 per scegliere il candidato e 96 per il test.

Le cifre seguenti sono identiche su [CPU](summary-cpu.json) e [Metal](summary-metal.json). Le due esecuzioni osservano gli stessi problemi. Il compito vicino seleziona il numero più vicino a zero, il lontano quello più distante. I controlli sono altre funzioni aritmetiche. La colonna del bivio misura le coppie per cui entrambi gli operatori vincono su tutto il vocabolario quando imponiamo il prefisso corretto. Le altre colonne misurano generazione libera.

| Configurazione | Vicino, funzioni /64 | **Vicino, coppie /32** | Bivio imposto /32 | Lontano, funzioni /16 | Lontano, coppie /8 | Controlli /16 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen originale | 1 | 0 | 0 | 0 | 0 | 16 |
| V134 | 4 | 0 | 0 | 0 | 0 | 15 |
| LoRA diretta | 3 | **0** | 1 | 0 | 0 | 15 |
| LoRA addestrata | 36 | **7** | 7 | 8 | 0 | 16 |
| Placebo della diretta | 5 | 1 | 2 | 0 | 0 | 15 |
| Placebo dell'addestrata | 4 | 0 | 0 | 0 | 0 | 11 |
| Diretta attivata solo al bivio | 4 | 0 | 0 | 0 | 0 | 15 |
| Addestrata attivata solo al bivio | 7 | 3 | 5 | 0 | 0 | 15 |
| Esempio risolto che rivela la regola | 51 | 19 | 32 | 12 | 6 | — |

**Limite principale.** I sette guadagni della LoRA addestrata sulla diretta si concentrano in quattro gruppi di nomi su otto, tutti nella frase che indica «primo» o «secondo». Differenze per gruppo +2, +2, +1, 0, 0, 0, +2, 0. Il [test bilaterale dei segni](audit.json) dà p = 0,125. Nessuna delle due LoRA completa una coppia sul compito lontano. **Nessuna promozione.** L'esempio nel prompt mostra la regola richiesta con altri nomi di fit. Il suo vantaggio costa 8.632 token elaborati sul vicino contro 5.299 di V134. Il conteggio dei token non misura la latenza.

## Dove si vede la regola

Il modello è denso. A ogni token attraversa tutti i 24 blocchi. Abbiamo confrontato 48 punti, due per blocco, all'inizio della risposta e subito prima dell'operatore. L'intervento sostituisce un solo vettore all'ultimo passo comune con quello dell'altra regola. Restano fermi token e cache precedenti del ricevente. Il controllo casuale ha la stessa norma dello spostamento. Lo scambio neutro verifica il ripristino della cache.

| Misura all'ingresso di `blk.14.attn_output.weight` | [Sviluppo CPU](dev-cpu.json) | [Test CPU](test-cpu.json) | [Test Metal](test-metal.json) |
|---|---:|---:|---:|
| Coppie ordinate dalla sonda | 16/16 | 32/32 | 32/32 |
| Singole richieste classificate a soglia zero | 22/32 | 59/64 | 60/64 |
| Scambio che sposta il margine nel verso richiesto su entrambi i lati | 16/16 | 16/32 | 16/32 |
| Attraversamenti dello zero | 3/32 | 2/64 | 2/64 |
| Spostamento medio del margine prima del controllo | +0,06153 | +0,01157 | +0,01163 |
| Effetto medio al netto del controllo casuale | +0,06516 | +0,02039 | +0,02040 |

Il blocco 14 è il quindicesimo contando da uno. La sonda legge il vettore `kqv_out-14` di 896 coordinate. In sviluppo, cercando il massimo su 48 sedi con etichette scambiate si raggiunge comunque il 100% al 95º percentile. Una buona classifica da sola è una prova debole. Per questo la scelta ha richiesto anche l'intervento ed è stata bloccata prima del test. In totale 7.680 scambi, altrettanti controlli casuali e 160 ripetizioni neutre riuscite. La differenza fra i logit di `<=` e `<` definisce il margine.

- Con il nome esplicito, il verso dello scambio concorda in 14 coppie su 16. Con l'ordinale in 2 su 16. I testi differiscono anche per altre parole. Con la LoRA addestrata le coppie corrette sono rispettivamente 0 e 7.
- Nella [scomposizione per testa](heads-test.json) la testa 1 scelta in sviluppo sposta il margine in media di +0,02295, con 27 coppie su 32 concordi. Lo scambio di tutte le teste insieme vale +0,01152. È una misura esplorativa della ricostruzione differenziabile, con errore massimo di 0,001524 rispetto ai margini nativi di controllo. Suggerisce compensazioni. Cancellare una testa sulla base di questa misura sarebbe prematuro.
- Il blocco 15 raggiunge 32/32 sul test ma solo 6/16 in sviluppo. Lo segnaliamo come ipotesi futura. La presenza di un segnale non identifica da sola la sede che determina la risposta.

## Tre modi di usare le registrazioni

**1. Scrittura diretta.** Abbiamo allineato 1.403 stati con e senza un esempio utile e rimosso la componente comune alle due regole al bivio. Una [regressione regolarizzata a rango ridotto](direct.py) approssima la variazione della proiezione. Al checkpoint scelto, scala 0,5, il residuo relativo pesato è 0,829. Il contesto cambia molte parti della rete contemporaneamente. L'approssimazione su questa singola proiezione non ha dato un vantaggio rispetto al placebo.

**2. Piccola LoRA addestrata.** [PyTorch su MPS](trained-fit.json) ha ottimizzato solo A e B sui token di risposta, fine inclusa. AdamW, lotti di 8, peso quadruplo al bivio. Prima del primo aggiornamento il percorso differenziabile corretto ha riprodotto i 1.403 vincitori del motore nativo e tutti i 96 segni. La [scelta sullo sviluppo](development.json) ha selezionato il checkpoint 64 fra 32, 64 e 96. Le due LoRA condividono strato, rango 2, alpha 2, 3.584 coefficienti F32 e dimensione di 14.784 byte. Differiscono per obiettivo e metodo di calcolo. I placebo rimescolano le righe di B e ne cambiano il segno conservando la norma.

La LoRA addestrata porta le coppie che producono da sole il prefisso previsto da 4 a 29 su 32. Attivarla soltanto al bivio perde gran parte di questo vantaggio. Il rilevatore si apre al bivio su 64/64 prefissi corretti imposti e su 34/64 generazioni libere. La [prova successiva](lettura/README.md) mantiene invece la LoRA accesa e usa una sonda distinta per scegliere un operatore.

**3. Ricostruzione inversa.** Con e senza LoRA addestrata abbiamo misurato lo stesso ingresso X e la differenza D nel residuo subito dopo la proiezione. Da 8.777 posizioni di 112 richieste, con rango osservato 896, abbiamo risolto `X ΔWᵀ ≈ D` e riportato la soluzione al rango 2. Il [prodotto ricostruito](inverse-fit.json) ha errore relativo **0,0004003%** rispetto a BA. I singoli fattori ammettono più rappresentazioni. Il confronto con i pesi noti avviene dopo il calcolo.

- Su [CPU](inverse-cpu.json) e [Metal](inverse-metal.json), 40/40 sequenze di sviluppo coincidono con l'adattatore addestrato, errori compresi. I 496 vincitori a token fissati coincidono per dispositivo, con differenze massime nei logits di 0,003791 e 0,009841. Lo sviluppo aveva già orientato la scelta del checkpoint.
- Sommare alla LoRA il suo negativo ripristina i 56 vincitori della base nel [campione di replay](paths.json), con piccoli residui numerici. Le 280 righe osservate con e senza tracing hanno scarto nullo. Ricostruire così richiede attivazioni interne appaiate. Il solo testo finale lascia indeterminate molte modifiche possibili.

## Vedere, verificare e riutilizzare

Scaricare [qwen.html](mappa/qwen.html) e aprirlo in Chrome. Funziona offline. In **Replay dei token** selezionare la versione e usare **Vai al confronto** o **Avvia**. La luce misura l'attività del residuo o il suo scarto da V134. In **Scambio delle attivazioni** si vedono gli interventi, le perturbazioni casuali e le 14 teste. Le [illustrazioni](illustrazione.md) sono schematiche. L'architettura con un blocco aggiuntivo è un'ipotesi.

Dalla radice del progetto con Python 3.11 o successivo e la sola libreria standard, in due directory di uscita nuove per evitare sovrascritture.

```sh
python3 -B -S -m research.e2.closure
python3 -B -S -m research.e2.lettura.audit
python3 -B -S -m research.e2.mappa.build --check
python3 -B -S -m research.e2.adapter research/e2/weights.json e2-adapters
python3 -B -S -m research.e2.adapter research/e2/inverse-weights.json e2-inverse
```

La [ricevuta principale](closure.json) comprende 71 file. Il primo comando controlla impronte, ricostruzione dei pesi, mappa, attivazioni pubblicate in forma ridotta, token, valutazioni e confronti. Il secondo esamina la prova aggiuntiva. Il terzo verifica che la mappa ottimizzata per telefono differisca dalla [versione archiviata](atlas.html) soltanto per il foglio di stile. Gli ultimi due ricostruiscono i quattro adattatori e i due placebo con verifica SHA-256. Per annullare la LoRA caricare `trained.gguf` e `negative.gguf` insieme alla base. Per confrontare la ricostruzione usare `inverse.gguf` da solo sulla stessa base. Gli adattatori non contengono Qwen.

L'audit portabile verifica i dati pubblicati. Per ripetere l'inferenza servono gli esatti [GGUF di ingresso](registration.json), NumPy e i binari `gguf-e2` e `gguf-trace` compilati con [llama.cpp alla revisione fissata](https://github.com/ggml-org/llama.cpp/tree/171527522610996f5f0acf12334e185156ca8f44). Il [driver](lab.py) accetta `GGUF_DEBUG_DATA_ROOT`, `E2_BASE` e `E2_ORIGINAL`. Per l'addestramento serve anche PyTorch. Gli script di laboratorio proteggono risultati esistenti e verificano l'impronta del binario originale. Una nuova build richiede una registrazione separata. Il confronto integrale di 779.431.680 valori su 5.130 posizioni si ricalcola con `python3 -m research.e2.backend --check` dove sono disponibili i file grezzi. Lo scarto massimo fra CPU e Metal è 0,035899, senza cambi di vincitore. In generazione libera le sequenze coincidono in 846 casi su 848. Le differenze riguardano il Qwen originale e il placebo diretto.

[Protocollo di analisi secondaria](secondary.md) · [Congelamento prima del test](seal.json) · [Tutte le risposte](runs/) · [Confronti CPU e Metal](backend.json) · [Verificatore](verify.py)
