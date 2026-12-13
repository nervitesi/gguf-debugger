# Ricostruzione selettiva con covarianza

Prova preregistrata sul Qwen2.5-Coder 0,5B F16 originale senza riaddestramento. L’obiettivo è verificare se conservare le correlazioni fra attivazioni recupera le risposte perse dalla conversione ternaria. Il [protocollo](protocol.md) e il codice sono stati pubblicati prima della calibrazione. Le colonne e gli hash dei candidati sono stati pubblicati prima di aprire sviluppo e test. Il [diario](journal.md) documenta anche la correzione della data editoriale del protocollo.

Sono state preparate 60 richieste nuove, con nomi disgiunti, 24 per calibrare, 12 per sviluppo e 24 per test. Il test comprende quattro coppie sul più vicino a zero, quattro sul più lontano e otto controlli aritmetici. Ogni funzione richiede una risposta completa, il formato previsto e 169 ingressi corretti. È un campione piccolo e scritto a mano. CPU e Metal sono repliche tecniche sugli stessi problemi.

## Metodi

I candidati derivano tutti dall’originale SHA e068c194d738e7a137fdc3f36f9352b67c24fde3d1f07f62fa408f5958bbae3a. Si modifica soltanto blk.14.attn_output.weight. Quattro candidati ripristinano esattamente 64 colonne originali dopo la conversione ternaria. Il confronto include l’originale e la proiezione interamente ternaria. Tutti gli altri byte del file sono stati confrontati e risultano invariati. Ogni copia è stata ricostruita da zero con la ricetta pubblicata e verificata contro lo SHA-256 completo. Le copie temporanee di verifica sono state eliminate.

La selezione diagonale usa l’energia di ogni coordinata. La selezione con covarianza completa considera anche le correlazioni. Per 64 passi sceglie la colonna che riduce maggiormente l’errore quadratico sulle uscite di calibrazione. Il test confronta questo algoritmo con il calcolo esplicito di ogni candidato su piccole matrici.

La variante protetta pesa le direzioni di uscita osservate prima dell’operatore e prima di EOS sulle risposte attese imposte della calibrazione. Usa M = I + 10 media(u uᵀ), con direzioni normalizzate. Queste direzioni sono proxy osservabili. Non abbiamo misurato la derivata del logit rispetto a ciascuna direzione. La protezione è quindi un’ipotesi sullo stato, da valutare attraverso le risposte native. I valori ripristinati vengono copiati dall’originale, disponibile nel laboratorio. Le attivazioni scelgono le colonne.

Su 222 stati di sviluppo separati l’errore locale rispetto alla proiezione originale è il seguente.

| Metodo | Errore relativo sulle uscite |
|---|---:|
| Ternario | 57,44% |
| Ripristino casuale | 56,29% |
| Ripristino diagonale | 53,17% |
| Covarianza completa | 46,96% |
| Covarianza con direzioni protette | 49,00% |

Il recupero numerico di una proiezione lascia aperta la correttezza dell’intera funzione. Il file conserva i tipi originali e non dimostra riduzione di spazio o accelerazione.

## Risposte complete e conclusione

Completate 432 generazioni libere, sei bracci su 36 richieste di sviluppo e test per due backend. Tutte le 216 coppie CPU/Metal hanno gli stessi token, lo stesso arresto e gli stessi esiti semantici. I margini numerici differiscono. I risultati del test sono i seguenti, identici su entrambi i dispositivi.

| Metodo | Funzioni vicine /8 | Coppie vicine /4 | Funzioni lontane /8 | Coppie lontane /4 | Controlli /8 |
|---|---:|---:|---:|---:|---:|
| Originale | 0 | 0 | 0 | 0 | 8 |
| Ternario | 0 | 0 | 0 | 0 | 7 |
| Casuale | 0 | 0 | 0 | 0 | 7 |
| Diagonale | 0 | 0 | 0 | 0 | 7 |
| Covarianza | 0 | 0 | 0 | 0 | 7 |
| Direzioni protette | 0 | 0 | 0 | 0 | 8 |

Nessun candidato supera il criterio preregistrato. Tutti restano a zero coppie sul compito principale. L’originale supera gli otto controlli aritmetici. Ternario, casuale, diagonale e covarianza perdono test-magenta-guard-1, la sottrazione. La variante protetta conserva tutti gli otto controlli. Questo è un risultato positivo circoscritto di conservazione, su un solo piccolo test. Non dimostra maggiore capacità del modello né un effetto causale delle direzioni scelte.

La covarianza migliora lo scarto locale anche su stati di sviluppo separati. Sui singoli ingressi numerici di test il diagonale ottiene 546 sul vicino e 455 sul lontano, contro 455 e 364 della covarianza. L’originale ottiene 540 e 377. Nessuno di questi conteggi equivale a una funzione interamente corretta. La variante protetta ottiene 273 e 273. Ridurre l’errore medio sulle uscite di uno strato può dunque conservare peggio dettagli decisivi della risposta.

L’originale propone, per esempio, min(abs(a), abs(b)) quando dovrebbe restituire uno degli argomenti con il suo segno. Per il più lontano propone max(a, b), che confronta valori e non magnitudini. Altre risposte aggiungono esempi estranei al formato. Su queste richieste l’errore comprende già la costruzione della funzione. Il solo recupero dell’originale non può correggere questi errori originali. Nel test l’originale termina 19 risposte su 24, la covarianza 16 e la variante protetta 14. La conservazione degli otto controlli non implica miglioramento dell’arresto complessivo.

Il replay a storia imposta fino all’operatore copre 1.536 posizioni e 233.373.696 coppie di logits. Nessun cambio del vincitore CPU/Metal, massimo scarto assoluto 0,01536084. audit.json riporta gli scarti per ogni posizione e il primo token divergente rispetto all’originale in generazione libera. I replay con tracing proseguono sull’intera risposta di riferimento fino alla predizione finale. I 24 controlli indipendenti on/off, due richieste per braccio e backend, verificano 528 righe con scarto nullo e nessun cambio del vincitore.

Il recupero da cache è stato provato su tutti i 24 rapporti con campionamento e chiamate native disabilitati. Zero nuove inferenze, rapporti invariati, ricevuta alterata rifiutata. cache-checks.json conserva il risultato. diagnostics.json conferma la ricostruzione esatta dei cinque GGUF. I modelli e i grezzi restano locali, con impronte e ricetta pubblicate.

La fase è conclusa. L’originale rimane il riferimento. Prima di ampliare il ripristino a più strati, una nuova ipotesi potrebbe confrontare la protezione con sensibilità causali dei logits, compreso EOS, invece delle sole direzioni osservate. Servirebbero calibrazione e test nuovi. Per correggere gli errori già presenti nell’originale occorre definire anche l’effetto desiderato sulla costruzione del codice, oltre alla fedeltà della proiezione. Queste ulteriori prove non sono state eseguite.

## Riproduzione

Dalla radice del progetto, per verificare i risultati pubblicati con Python 3.11 o successivo e la libreria standard usare il verificatore.

```sh
python3 -B -S -m research.ternary2.verify
```

La ricostruzione dei cinque candidati richiede NumPy e l’originale con l’impronta indicata in weights.json. Crea nuovi file nella destinazione.

```sh
python3 -m research.ternary2.recover /percorso/originale.gguf /percorso/candidati
```

Per ricalcolare i confronti dei logits grezzi salvati nel laboratorio usare NumPy e i file in traces/ternary2.

```sh
python3 -m research.ternary2.audit --raw
```
