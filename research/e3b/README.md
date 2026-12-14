# E3b · Capacità corrette e ricostruzioni autonome

**La copia di lettere è corretta in tutti i 26 simboli verificati su CPU e Metal. La ricostruzione del suo circuito non generalizza alle lettere escluse dal fit.** Per l’addizione abbiamo ottenuto un sostituto autonomo corretto su 22/22 nuovi casi, ma l’equivalenza con il meccanismo interno di Qwen fallisce. Non dichiariamo estratto un circuito neurale generalizzabile.

Il modello originale resta congelato, SHA-256 e068c194d738e7a137fdc3f36f9352b67c24fde3d1f07f62fa408f5958bbae3a. Nessun riaddestramento di Qwen. I sostituti hanno coefficienti stimati dalle risposte o dagli stati originali. Questa stima è apprendimento statistico dei sostituti, con calcolo algebrico diretto. Il [diario](journal.md) conserva i checkpoint su entrambi i repository.

## Screening

Il [protocollo](protocol.md) fissa quattro capacità e una soglia di almeno 11/12 sul pilota per entrambi i dispositivi. Le sequenze sono riproducibili fra backend.

| Capacità | CPU | Metal |
|---|---:|---:|
| Addizione di cifre | 12/12 | 12/12 |
| Negazione di interi | 2/12 | 2/12 |
| Copia di una lettera | 12/12 | 12/12 |
| Recupero dell’ultima lettera | 10/12 | 10/12 |

È stata scelta prima l’addizione secondo l’ordine registrato. Dopo il fallimento della sua conferma causale e della soglia di competenza originale, si è provata la copia secondo il [protocollo separato](copy/protocol.md).

## Addizione autonoma

I dati di addizione includono 44 casi di fit, 22 di sviluppo e 22 di conferma, disgiunti per coppie di cifre e separati dal pilota. Qwen ottiene 42/44, 22/22 e 17/22 su ciascun backend. I due errori di fit, 0+2 restituito come 3 e 1+1 come 1, sono conservati nel calcolo dei coefficienti.

Il sostituto usa sei caratteristiche fisse, 1, a, b, a², ab e b². I coefficienti provengono soltanto dalle risposte numeriche di Qwen tramite pseudoinversa. La struttura polinomiale, l’arrotondamento e il dominio sono scelte progettuali umane. Le risposte matematiche servono solo alla valutazione. Non sostituiamo le risposte errate di Qwen prima della stima.

La formula ricostruita, prima dell’arrotondamento, è approssimativamente

    0,01994 + 0,96478 a + 1,02094 b + 0,003518 a² − 0,000089 ab − 0,001828 b²

I coefficienti completi e i controlli sono in models.json. Sono stati pubblicati prima delle risposte di conferma.

| Sistema su conferma | CPU | Metal |
|---|---:|---:|
| Qwen originale | 17/22 | 17/22 |
| Sostituto polinomiale | 22/22 | 22/22 |
| Coefficienti casuali di pari norma | 0/22 | 0/22 |
| Risposte di fit rimescolate | 2/22 | 2/22 |

Il candidato generalizza correttamente a queste coppie. Il calcolo è autonomo, con interi già separati in ingresso. Non include comprensione linguistica. Le formulazioni non sono bilanciate fra le partizioni. Lo sviluppo usa la prima formulazione, la conferma la seconda, entrambe presenti nel fit. Non possiamo attribuire causalmente la caduta di Qwen alla sola formulazione, poiché cambiano anche le coppie. Nessun vantaggio generale del sostituto è dimostrato.

La selezione causale sullo sviluppo sceglie il sito 40, uscita del blocco 16 contando da zero. Sullo sviluppo lo scambio porta al primo token del donatore in 22/22 casi, contro 0/22 del controllo casuale. In conferma si scende a 13/22, ancora contro 0/22 casuale. Il sostituto prevede correttamente solo 9/22 degli scambi se si richiede anche il risultato numerico del donatore. La coordinata lineare letta dal residuo prevede soltanto 3/22. È sotto la soglia del 90% fissata per l’equivalenza causale. Si misura il primo token numerico, che per un risultato a due cifre non equivale alla risposta completa.

Il ripristino neutro conserva il vincitore in tutti i casi, con scarti massimi sui tre logits registrati di 0,000378 CPU e 0,003949 Metal. Il passaggio da prefill in batch a replay singolo impedisce di assumere identità bit per bit. La necessità tramite ablazione non è stata misurata.

## Copia di lettere

Qwen copia correttamente A..L nel pilota, M..S nello sviluppo e T..Z nella conferma. Sono 26/26 lettere su entrambi i dispositivi, con una formulazione e senza esempi risolti. La conclusione riguarda questo dominio di lettere maiuscole.

Il sostituto è stimato soltanto sulle 12 catture di A..L. L’ingresso è l’embedding originale del token con spazio prima della lettera. Una trasformazione a rango 12 ricostruisce il residuo finale normalizzato. Le righe di uscita originali per A..Z leggono la lettera prevista. Gli embedding di tutti i simboli sono pesi disponibili prima della conferma. Nessuna attivazione delle lettere escluse entra nel candidato. Il preprocessore riceve una lettera isolata. La lettura della lettera dal prompt resta una capacità del solo Qwen.

| Sistema | Fit A..L | Sviluppo M..S | Conferma T..Z |
|---|---:|---:|---:|
| Qwen | 12/12 | 7/7 | 7/7 |
| Sostituto lineare CPU | 12/12 | 0/7 | 0/7 |
| Sostituto lineare Metal | — | 0/7 | 0/7 |
| Stati bersaglio rimescolati | — | 0/7 | 0/7 |
| Ricostruzione casuale di pari norma | — | 0/7 | 0/7 |

Il candidato riproduce le lettere di fit e fallisce sui nuovi simboli. In conferma lo scambio del residuo finale di Qwen trasferisce il primo token del donatore in 7/7 casi, contro 0/7 casuali. Conferma che quel residuo contiene una rappresentazione utilizzabile della risposta già calcolata. Non identifica le operazioni che trovano e trasferiscono la lettera nel testo. Il sostituto fallisce le corrispondenti predizioni, quindi non supera l’equivalenza causale. Il ripristino neutro è esatto sui logits registrati CPU e ha scarto massimo 0,002028 su Metal, senza cambi del vincitore.

## Esecuzione realmente indipendente

Entrambi i sostituti sono stati avviati in processi separati, in directory temporanee con soli codice e coefficienti, senza GGUF, runtime llama.cpp, servizi o attivazioni di conferma. Il ramo CPU usa Python isolato e libreria standard. Il ramo GPU è un piccolo eseguibile Swift che carica le matrici e calcola il risultato attraverso un kernel Metal. Le prove GPU sono registrate con il nome del dispositivo. CPU usa float64, Metal float32.

L’addizione usa sei coefficienti. La copia usa 69.888 scalari per embedding, medie, fattori di ricostruzione e lettura finale. Il JSON del candidato di copia occupa circa 1,325 MB, oltre al programma, all’eseguibile e alle librerie di sistema. Non sono pubblicati i binari compilati. Possono essere ricostruiti con swiftc da metal.swift e copy/metal.swift. Le dimensioni vanno interpretate insieme al fallimento del trasferimento della copia.

Le misure temporali nei rapporti includono avvio dei processi e compilazione dello shader Metal. Per l’addizione sono circa 31 ms CPU e 546 ms Metal per 22 casi in una singola esecuzione. Non sono benchmark di latenza a regime. Manca una misura comparabile del costo di Qwen e della memoria completa dei due sistemi, quindi non deduciamo accelerazione o efficienza complessiva.

## Riproduzione e limiti

I protocolli, i coefficienti, le scelte dei siti e i checkpoint precedono le relative conferme. Il diario documenta una correzione del sincronizzatore delle sottocartelle, completata prima delle inferenze sulle nuove lettere. Non abbiamo modificato il modello originale. I file grezzi restano locali e vincolati dagli hash.

L’audit portabile usa Python 3.11 o successivo e la libreria standard.

    python3 -B -S -m research.e3b.audit

L’esecutore dell’addizione riceve il piccolo oggetto derived di models.json come file, poi coppie JSON dallo standard input. autonomous.py funziona senza importare il progetto. Per Metal compilare il file Swift corrispondente e passargli lo stesso JSON.

Il ricostruttore di copia usa un file con shared e weights, estratti da copy/models.json. weights è il campo derived, shuffled o random. copy/autonomous.py riceve una lettera JSON per riga. copy/metal.swift usa lo stesso file.

Le equazioni normali del polinomio vengono ricalcolate indipendentemente nell’audit. Il controllo raw_check.py ha riaperto 136 primi passi appaiati con 20.663.296 coppie di logits. Nessun vincitore differisce, scarto massimo 0,01865542. Le 136 sequenze principali e le 14 della copia coincidono fra backend. Sono 300 generazioni libere complessive, con scambi nativi separati. Dodici rapporti sono stati riaperti dalla cache con inferenza disabilitata e una ricevuta alterata è stata rifiutata. Sei test coprono partizioni, risposte attese, domini dei due esecutori, ricomputazione dell’evidenza e rifiuto di coefficienti alterati.

**Esito.** Abbiamo individuato una capacità eseguita correttamente da Qwen e ottenuto un algoritmo autonomo dell’addizione corretto sui casi nuovi. La decompilazione del meccanismo interno resta incompleta. La via da verificare successivamente è isolare il trasferimento della rappresentazione del simbolo e le operazioni che lo governano, invece di approssimare l’intero residuo con una regressione da pochi simboli. Quella nuova prova non è stata eseguita.
