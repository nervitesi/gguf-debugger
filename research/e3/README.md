# E3 · Tentativo di estrazione del confronto fra interi

**Nessun circuito autonomo di confronto è stato validato.** Qwen non supera i criteri di competenza nei due formati provati. Il piccolo esecutore ricostruito riproduce il bias di risposta del modello. Accordo comportamentale e dimensioni ridotte richiedono anche verifica della capacità e provenienza causale.

Il modello originale resta invariato, SHA-256 e068c194d738e7a137fdc3f36f9352b67c24fde3d1f07f62fa408f5958bbae3a. Nessun riaddestramento di Qwen. I 21 coefficienti del candidato sono stimati con un calcolo ridge diretto sui margini Qwen di 60 casi. Questa stima è apprendimento statistico del sostituto. Non usa le etichette matematiche per calcolare i coefficienti.

## Competenza originale

Il [protocollo](protocol.md) fissa pilota, partizioni, soglie e controlli prima delle risposte. Il pilota usa 12 coppie, due formulazioni e associazione A/B invertita, con segni, uguaglianze, ordine e cifre differenti. Qwen risponde sempre A, ottenendo 24/48 su ciascun dispositivo. La soglia fissata era 90%. Nel sottoinsieme di sviluppo sulle cifre 0..9 raggiunge 11/20. Questo criterio fallisce anch’esso.

Un [secondo pilota](numeric-protocol.md), pubblicato prima delle nuove risposte, chiede direttamente il numero maggiore sulle stesse coppie. Ottiene 18/24 sia CPU sia Metal. Per esempio, con 7 e 2 risponde 2 in entrambe le formulazioni. Con 101 e 99 risponde 99. Anche questa prova fallisce la soglia del 90%. Le coppie erano già osservate nel formato A/B, perciò questa è una diagnosi di formulazione. Non dimostra scarsa competenza su ogni possibile modo di chiedere il confronto.

Le osservazioni successive restano controlli esplorativi sulla ricostruzione di un comportamento errato.

## Candidato indipendente

La ricostruzione usa una codifica one-hot delle due cifre e una somma pesata con intercetta, con 21 scalari. La conferma comprende 20 coppie mai usate nella stima o nella scelta del sito. I coefficienti e il sito sono stati pubblicati prima della conferma. La codifica riceve interi già separati e rifiuta ingressi fuori da 0..9. Il candidato non interpreta testo.

| Sistema su conferma | Corrette /20 | Accordo con decisione iniziale Qwen /20 | Errore relativo dei margini CPU |
|---|---:|---:|---:|
| Qwen originale | 9 | 20 | — |
| Candidato ricavato dai margini | 9 | 20 | 16,25% |
| Coefficienti casuali di pari norma | 9 | 20 | 37,47% |
| Margini di fit rimescolati | 9 | 20 | 31,71% |
| Risposta costante A | 9 | 20 | — |
| Confronto manuale di riferimento | 20 | — | — |

Il candidato calcola meglio l’ampiezza dei margini rispetto ai controlli, ma tutte le decisioni rimangono A. Il criterio di accuratezza fallisce. Il 100% di accordo con Qwen è spiegato anche dalla risposta costante. Nessuna evidenza di algoritmo di confronto estratto.

L’esecutore è stato copiato con i coefficienti in una directory temporanea e avviato con Python isolato, ambiente vuoto e libreria standard. In quella directory sono presenti soltanto infer.py e model.json, senza GGUF o attivazioni di test. Il codice non accede ad altri file oltre al modello di coefficienti. Usa 490 byte di JSON e 767 byte di codice, oltre all’interprete Python e alle librerie standard. Il processo registra circa 20,7 MB di memoria di picco su macOS. Una singola esecuzione dei 20 casi richiede circa 28 ms includendo l’avvio di Python. Il costo aritmetico per caso comprende due accessi ai coefficienti, due somme e una soglia. Mancano misure comparabili di latenza e memoria di Qwen. Non deduciamo un’accelerazione. Il candidato autonomo è CPU, confrontato con le osservazioni di Qwen su CPU e Metal.

## Tracciabilità e interventi

Registrati tutti i 48 siti, ingressi alle attenzioni e residui finali dei 24 blocchi. Sui 200 stati di fit, sviluppo e conferma delle due repliche, la proiezione finale è ricalcolata dalle righe dell’embedding condiviso e dalla normalizzazione RMS del GGUF originale. Lo scarto massimo del margine è 0,00000295. È una verifica matematica della lettura finale, senza decompilazione dell’algoritmo che produce il residuo.

Sul solo sviluppo CPU lo scambio di stati, al netto di perturbazioni casuali di pari norma, seleziona l’uscita del blocco 15 contando da zero, sito 39. In conferma l’effetto medio firmato sui margini è +0,06603 su CPU e +0,06612 su Metal. Nessuno dei 20 scambi a quel sito cambia il vincitore A. Lo spostamento del margine si riproduce, ma il circuito non dimostra sufficienza per una decisione corretta. La necessità tramite ablazione non è stata misurata.

I ripristini neutrali conservano sempre il vincitore, con scarti massimi sui tre logits registrati di 0,000122 su CPU e 0,001803 su Metal. Il primo raccoglitore pretendeva uguaglianza esatta fra prefill in batch e replay singolo, interrompendosi senza salvare due risultati. Questo limite è documentato nel diario. Il nuovo raccoglitore salva prima il risultato e riporta lo scarto. Le differenze numeriche limitano le conclusioni di equivalenza esatta.

Il piccolo esecutore non contiene uno stato corrispondente al residuo di Qwen e non riproduce gli interventi su quel residuo. L’equivalenza causale fra le due architetture resta non dimostrata. I coefficienti sono una distillazione algebrica dei margini osservati.

## Verifiche e riproduzione

344 generazioni libere registrate nei piloti e nelle tre partizioni, senza contare i controlli addizionali fra binari. Le 148 sequenze del primo pilota e delle partizioni coincidono CPU/Metal. Sedici confronti addizionali fra il binario E2 congelato e quello E3 riproducono esattamente testi e frames. Otto rapporti di osservazione sono stati riletti con inferenza disabilitata. Una ricevuta alterata è rifiutata. I file grezzi restano locali e vincolati dagli hash.

Il verificatore portabile ricalcola punteggi, effetti, equazioni normali del candidato e predizioni autonome con Python 3.11 o successivo e libreria standard.

    python3 -B -S -m research.e3.audit

Per provare il candidato autonomo, estrarre l’oggetto derived da models.json in un piccolo file JSON e avviare autonomous.py con Python isolato. Il processo legge coppie JSON di cifre dallo standard input. Non richiede import del progetto o NumPy. Le predizioni sono conservate in evaluation.json.

Cinque test verificano le partizioni, il pilota, il dominio del candidato, l’audit e il rifiuto di coefficienti alterati. Il codice di raccolta originale rifiuta sovrascritture. Le osservazioni e gli esiti negativi sono conservati.

## Conclusione

Questa fase ha prodotto una procedura riproducibile di osservazione, intervento e ricostruzione autonoma. Il candidato ottenuto riproduce un bias. Non abbiamo raggiunto il trasferimento di una capacità matematica. Prima di ampliare il tentativo serve una capacità dimostrata da Qwen in un pilota robusto, oppure un modello sorgente più competente sul compito. Nessuna delle 100 coppie già osservate può valere come nuova conferma indipendente. E3 è conclusa con esito negativo per l’estrazione del confronto nelle condizioni provate.
