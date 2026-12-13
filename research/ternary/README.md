# Qwen con pesi ternari e ripristino selettivo

Esperimento senza riaddestramento sul GGUF originale Qwen2.5-Coder 0,5B F16. Il [protocollo](protocol.md) fissa cinque bracci, pubblicati prima delle generazioni. La ternarizzazione usa tre simboli e una scala per riga. I valori vengono dequantizzati e salvati nel tipo GGUF preesistente per poterli eseguire sul motore CPU e Metal già verificato.

Questa scelta permette di isolare la perdita di precisione. Le dimensioni del file e il costo delle moltiplicazioni rimangono quelli della rappresentazione originale. [BitNet b1.58](https://arxiv.org/abs/2402.17764) descrive una ricetta di addestramento. Una conversione diretta di Qwen richiede prove proprie.

## Ricostruzione dalle attivazioni

Per la proiezione dell'attenzione del blocco 14 ho misurato l'energia delle attivazioni su 1.403 stati del fit E2. Ho combinato tale energia con l'errore dei pesi di ogni colonna e ripristinato le 64 più rilevanti. Sono 57.344 coefficienti originali su 802.816, il 7,14%. Il controllo casuale ripristina la stessa quantità con seme fissato. Le attivazioni determinano quali colonne conservare. I loro valori vengono dall'originale, disponibile nel laboratorio. La prova non ricava pesi sconosciuti dalle sole attivazioni.

| Proiezione | Errore relativo sui pesi | Errore sulle uscite di fit | Errore sulle uscite di sviluppo |
|---|---:|---:|---:|
| Ternaria | 56,10% | 57,00% | 52,67% |
| Ripristino dalle attivazioni | 53,11% | 53,64% | 50,44% |
| Ripristino casuale | 54,12% | 55,80% | 52,04% |

La selezione approssima la covarianza con la sua diagonale. Le metriche della tabella usano invece i prodotti completi e includono le correlazioni. Le due catture di controllo dell'originale coincidono con gli stati di V134 usati per il fit. Prima del blocco 23 i pesi delle due basi coincidono. Nessun gradiente, ottimizzatore o etichetta di test è usato per modificare i candidati.

## Confronto delle risposte

Il benchmark riusa i 96 problemi E2, già noti, con 64 richieste vicine, 16 lontane e 16 controlli. Conta una funzione come corretta solo se termina e supera tutti i 169 ingressi e i controlli sintattici. Le coppie richiedono entrambe le regole opposte corrette. È una valutazione descrittiva su codice circoscritto, senza stima delle capacità generali di Qwen.

Completate 960 generazioni, 480 per dispositivo. I conteggi della tabella coincidono su CPU e Metal salvo il controllo casuale indicato. Confrontati 433.017.600 valori di logit su 2.850 posizioni a prefisso fissato. Nessun vincitore diverso fra dispositivi, scarto massimo assoluto 0,0283232. In generazione libera differiscono tre sequenze su 480 coppie di esecuzioni. Una è dell'originale, una del ternario locale e una del casuale. Il ripristino selettivo e il globale coincidono in tutti i casi. Nel controllo indipendente con e senza tracing, 280 righe hanno scarto nullo. Sei test specifici superati, inclusa la rilevazione di indici di selezione alterati.

I risultati completi sono nell'[audit](audit.json), con le sequenze di token e il confronto dei logits a ogni posizione di replay. Il [diario](journal.md) conserva i progressi.

| Modello | Funzioni vicine /64 | Coppie vicine /32 | Funzioni lontane /16 | Controlli /16 |
|---|---:|---:|---:|---:|
| Originale | 1 | 0 | 0 | 16 |
| Una proiezione ternaria | 1 | 0 | 0 | 15 |
| Ripristino dalle attivazioni | 0 | 0 | 0 | 15 |
| Ripristino casuale | 0 | 0 | 0 | 14 CPU, 15 Metal |
| 168 matrici ternarie | 0 | 0 | 0 | 0 |

Il conteggio singolo della versione ternaria nasconde una sostituzione. Perde una funzione prima corretta e ne guadagna una diversa. Sul vicino i singoli ingressi numerici superati scendono da 5.224 a 2.609 su CPU e 2.615 su Metal. Il ripristino selettivo raggiunge 2.823 contro 2.183 del casuale su entrambi, ma nessuna funzione completa. Tutte le varianti locali perdono il controllo test-guard-14 aggiungendo testo estraneo alla funzione. Il casuale perde un ulteriore controllo su CPU. Il globale emette ripetizioni, senza terminare nei 96 casi.

L'originale stesso risolve poche richieste con questo vincolo di formato e non è una misura generale delle capacità Python. Non c'è evidenza per promuovere uno dei candidati. L'errore medio sulle uscite di uno strato, la correttezza semantica e la capacità di terminare sono obiettivi distinti. Questa prima selezione di 64 colonne migliora il primo senza dimostrare un recupero degli altri.

Una prosecuzione motivata sarebbe una ricostruzione che tenga conto delle correlazioni fra attivazioni e protegga esplicitamente le direzioni di uscita importanti. Il confronto dovrebbe essere fissato su nuove richieste e misurare anche arresto e testo estraneo. Aumentare il numero di coefficienti conservati senza tale verifica potrebbe limitarsi ad avvicinare il modello all'originale.

## Riproduzione

Dalla radice del progetto, l'audit dei risultati pubblicati usa Python 3.11 o successivo e la libreria standard.

```sh
python3 -B -S -m research.ternary.audit
```

Per ricostruire i quattro candidati servono NumPy e l'esatto originale indicato in [weights.json](weights.json). La destinazione deve consentire la creazione di nuovi file.

```sh
python3 -m research.ternary.recover /percorso/qwen-originale.gguf /percorso/candidati
```

L'esportatore verifica l'impronta di ogni copia. I quattro GGUF sono già stati rigenerati indipendentemente e confrontati byte per byte con quelli della prova. Le copie di verifica sono state eliminate. I [controlli dei tensori](tensors.json) confermano una sola matrice modificata per ogni variante locale e 168 per la globale. Per ricalcolare i confronti integrali usare `python3 -m research.ternary.audit --check-raw`, con NumPy e i file grezzi locali in traces/ternary. Il laboratorio usa i binari originali di E2 e non cambia i risultati E2 congelati.
