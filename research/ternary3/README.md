# Ricostruzione protetta dalle sensibilità dei logits

Nuova prova preregistrata sul Qwen2.5-Coder 0,5B F16 originale, senza riaddestramento. Confronta la protezione delle direzioni osservate in ternary2 con una protezione basata sugli effetti di interventi nel residuo interno. Il [protocollo](protocol.md) fissa sette bracci prima delle misure. Le colonne e gli hash dei candidati sono stati pubblicati prima delle risposte di sviluppo e test. Il [diario](journal.md) conserva i progressi.

## Che cosa misura il nuovo esecutore

Il binario separato gguf-causal interviene su ffn_inp-14, immediatamente dopo la proiezione dell’attenzione del quindicesimo blocco. Riavvolge l’ultimo slot della cache KV e ripete l’ultimo token sulla stessa storia precedente. Perturba 32 direzioni ortonormali prefissate e legge due logits. Il binario E2 congelato resta disponibile per i confronti e per le generazioni.

Sul bivio leggiamo la differenza tra operatore inclusivo e stretto. Alla fine leggiamo EOS meno il maggiore concorrente dell’originale, scelto una volta prima delle perturbazioni. La differenza fra gli interventi positivi e negativi, divisa per due volte la loro ampiezza, stima la sensibilità in ciascuna direzione. La ricostruzione riguarda soltanto questo sottospazio di 32 dimensioni. Il residuo ne ha 896.

Abbiamo misurato 40 stati di 24 richieste nuove, con 2.560 perturbazioni principali. I controlli delle prime quattro direzioni su quattro stati passano sia dimezzando l’ampiezza sia replicando su CPU. La soglia fissata richiede coseno almeno 0,95 e norma entro il 20%. Il minimo coseno misurato supera 0,999. Questi controlli sostengono l’affidabilità numerica in quei punti, senza verificare ogni direzione su ogni richiesta.

Otto confronti indipendenti riproducono tutti i logits dell’esecutore E2 esattamente. Il residuo perturbato è inoltre identificato ricalcolando uscita del blocco precedente più proiezione dell’attenzione, con errore massimo inferiore a 0,000001. Le perturbazioni nulle e i ripristini sham coincidono con la baseline. Le misure e le ricevute sono pubblicate in sensitivity-rows.json. Il verificatore ricalcola differenze finite e giudizi di affidabilità.

## Come vengono scelti i pesi

I sette bracci sono originale, ternario della singola proiezione, ripristino casuale, diagonale, con covarianza, con direzioni osservate e con sensibilità causali. Ogni ripristino conserva esattamente 64 colonne originali su 896. I loro valori vengono dall’originale. Le attivazioni e le misure guidano la scelta delle colonne. Non ricaviamo pesi sconosciuti da una risposta desiderata.

La variante causale usa M = I + 10 media(g gᵀ), con sensibilità normalizzate. Lo stesso algoritmo della prova precedente sceglie 64 colonne minimizzando l’errore di proiezione pesato dalla metrica M e dalla covarianza delle attivazioni di calibrazione. Tutte le sensibilità provengono dalla calibrazione. Una sola configurazione è fissata per ciascun metodo. Nessuna selezione sui risultati di test.

Su stati di sviluppo separati l’errore relativo della proiezione è il seguente.

| Metodo | Errore sulle uscite di sviluppo |
|---|---:|
| Ternario | 57,24% |
| Casuale | 55,92% |
| Diagonale | 52,90% |
| Covarianza | 46,81% |
| Direzioni osservate | 48,21% |
| Sensibilità causali | 46,89% |

Le sei copie GGUF sono state ricostruite da zero e confrontate con l’impronta dell’intero file. Tutti i byte esterni alla proiezione modificata risultano identici. Le copie temporanee di verifica sono state eliminate. I valori sono dequantizzati nel tipo preesistente. Nessun vantaggio di spazio o velocità dimostrato.

## Risultati completi

Terminate 504 generazioni libere, sette bracci su 36 richieste di sviluppo e test per due backend. Tutte le 252 coppie CPU/Metal producono gli stessi token, arresti ed esiti semantici. Il test nuovo comprende quattro coppie sul più vicino a zero, quattro sul più lontano e otto controlli aritmetici. Ogni funzione richiede il formato previsto, EOS entro 64 token e 169 ingressi corretti. È un campione piccolo scritto a mano, senza stima delle capacità generali.

| Metodo | Funzioni vicine /8 | Coppie vicine /4 | Funzioni lontane /8 | Coppie lontane /4 | Controlli /8 |
|---|---:|---:|---:|---:|---:|
| Originale | 0 | 0 | 0 | 0 | 8 |
| Ternario | 0 | 0 | 0 | 0 | 6 |
| Casuale | 0 | 0 | 0 | 0 | 6 |
| Diagonale | 0 | 0 | 0 | 0 | 6 |
| Covarianza | 0 | 0 | 0 | 0 | 7 |
| Direzioni osservate | 0 | 0 | 0 | 0 | 8 |
| Sensibilità causali | 0 | 0 | 0 | 0 | 7 |

I conteggi coincidono su CPU e Metal. Nessun candidato supera il criterio preregistrato. La variante causale perde test-palladium-guard-0, la somma. Produce l’espressione corretta e poi aggiunge esempi e una chiusura Markdown, che rendono la risposta incompatibile con il formato richiesto. La protezione precedente conserva gli otto controlli dell’originale. La protezione causale supera sette controlli, la covarianza sette, diagonale e casuale sei. Il suo errore locale inferiore a quello della protezione precedente non ne garantisce la correttezza semantica o il formato.

L’originale termina tutte le 24 risposte di test. La variante causale ne termina 22, la covarianza 20 e la protezione precedente 22. Tutti gli originali sul vicino sono errati pur terminando. Per esempio Qwen propone min(a, b) per scegliere il più vicino a zero e max(a, b) per il più lontano. Non costruisce il confronto fra magnitudini richiesto, e tratta allo stesso modo le due regole di parità.

Questa osservazione spiega un limite della sede misurata. Le sensibilità sono misurate sulla risposta corretta imposta fino al bivio o a EOS. In generazione libera il modello spesso prende un’altra strada prima di raggiungere quel bivio. La metrica protegge inoltre l’effetto dell’originale. Non contiene un obiettivo che sposti esplicitamente la risposta sbagliata verso quella desiderata. Il test non dimostra l’impossibilità di una correzione causale. Mostra che questa protezione, in questo sottospazio e con questi prompt, non la realizza. Lo zero su tutte le coppie limita anche il potere discriminante del campione sulla metrica principale.

Il replay fino all’operatore confronta 306.302.976 coppie di logits su 2.016 posizioni. Massimo scarto assoluto CPU/Metal 0,01809764. Un solo vincitore differisce, nel diagonale su test-niobium-far-1, posizione 3 contando da zero. CPU sceglie _left, Metal _right, con punteggi quasi pari. È un prefisso imposto. Tutte le generazioni libere coincidono. Le differenze per ogni posizione sono in audit.json. I controlli indipendenti tracing on/off, estesi alla risposta di riferimento, coprono 672 righe con scarto nullo e nessun cambio del vincitore.

La prova dei retry ha riletto tutti i 28 rapporti con campionamento e chiamate native disabilitati. Zero nuove inferenze, rapporti identici e ricevuta alterata rifiutata. I grezzi, i sei modelli e le ricevute integrali restano locali. Le ricette, gli hash, le risposte e l’audit sono pubblicati.

## Direzione successiva

La fase è chiusa senza promuovere candidati. Lo strumento di intervento ora permette di misurare sensibilità locali native e verificarle fra dispositivi. Una prosecuzione motivata dovrebbe partire dal primo scarto della generazione libera rispetto alla risposta desiderata, includendo la costruzione del codice. Occorre distinguere un obiettivo di correzione dal recupero dell’originale e conservare controlli per risposte già corrette. La misura in 32 direzioni resta parziale. Un confronto futuro che attribuisca un vantaggio alla causalità dovrebbe includere anche una metrica casuale nello stesso sottospazio. Queste ulteriori prove non sono state eseguite.

## Riproduzione

Dalla radice del progetto, per verificare i risultati pubblicati con Python 3.11 o successivo e la libreria standard, usare il verificatore.

```sh
python3 -B -S -m research.ternary3.verify
```

La ricostruzione richiede NumPy e l’originale F16 con SHA-256 e068c194d738e7a137fdc3f36f9352b67c24fde3d1f07f62fa408f5958bbae3a. La destinazione riceve nuovi file.

```sh
python3 -m research.ternary3.recover /percorso/originale.gguf /percorso/candidati
```

Per riaprire i file grezzi salvati nel laboratorio e controllare tutti i logits del replay usare NumPy.

```sh
python3 -m research.ternary3.audit --raw
```

La misura delle sensibilità è implementata in sensitivity.py. I coefficienti della base ortonormale sono deterministici dal seme 217033. I file grezzi sono conservati in traces/ternary3. La registrazione completata resta un’evidenza da verificare. Una nuova esecuzione richiede una cartella separata per conservare le osservazioni precedenti.
