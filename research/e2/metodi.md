# Come si può migliorare Qwen

Aggiornato il 13 dicembre 2026 · [Risultati di E2](README.md) · [Mappa del percorso](mappa/qwen.html)

**LoRA risponde alla domanda «quali numeri posso cambiare?».** Per progettare un esperimento dobbiamo risolvere anche altre tre questioni. Da dove viene la risposta giusta? Come calcoliamo la modifica? Come decidiamo se conservarla? Per esempio, una LoRA può imparare imitando una soluzione, confrontando due risposte o ricevendo il punteggio di test automatici. In E2 abbiamo anche scritto una LoRA direttamente da due registrazioni, senza un ciclo di ottimizzazione.

## 1. Da dove viene il segnale di apprendimento

| Strada | Cosa vede il modello | Prova possibile sul codice |
|---|---|---|
| Preaddestramento da zero | Sequenze di cui predire il token successivo. Si apprendono anche sintassi e rappresentazioni di base. | Un circuito didattico controllato. Per un assistente Python generale il costo è di un altro ordine. Il [rapporto Qwen2.5-Coder](https://arxiv.org/abs/2409.12186) descrive una famiglia costruita continuando il preaddestramento su oltre 5.500 miliardi di token. |
| [Preaddestramento continuato](https://aclanthology.org/2020.acl-main.740/) | Altro testo del dominio, tipicamente senza coppie istruzione-risposta. | Migliorare la familiarità con una libreria Python. Prevedere controlli per il comportamento nelle altre richieste. |
| [Supervisione su istruzioni](https://arxiv.org/abs/2210.11416) | Richiesta e risposta di riferimento. Si penalizza l'errore sui token desiderati. | È il metodo della LoRA addestrata in E2. Confrontare in seguito riferimenti corretti di forme sintattiche diverse. |
| [Distillazione](https://arxiv.org/abs/1503.02531) | Risposte o probabilità di un insegnante. Le probabilità conservano anche informazioni sulle alternative. | Usare nel fit una rete più capace o [lo stesso Qwen aiutato dal contesto](https://arxiv.org/abs/2209.15189). Controllare le soluzioni prima di trasferirle. |
| [Preferenze dirette, DPO](https://arxiv.org/abs/2305.18290) | Per la stessa richiesta una risposta preferita e una scartata. | Dare entrambe le funzioni che differiscono per un solo carattere e invertire la preferenza quando cambia il testo. Evitare di etichettare come sbagliate due implementazioni equivalenti. |
| [Feedback umano e RLHF](https://arxiv.org/abs/2203.02155) | Esempi e valutazioni umane, per esempio una graduatoria usata per apprendere una ricompensa. | Utile per leggibilità e qualità della spiegazione, difficili da decidere con un singolo test numerico. |
| [Rinforzo sul codice](https://arxiv.org/abs/2207.01780) e ricompense verificabili | Si generano proposte e se ne misura il comportamento. [GRPO](https://arxiv.org/abs/2402.03300) è un possibile algoritmo di aggiornamento che confronta risposte in gruppo. | Premiare le due versioni corrette insieme e controllare a parte le regressioni. Il calcolo costa più generazioni. Se nessuna proposta riesce, il segnale binario può essere poco informativo. |
| [Supervisione dei passaggi](https://arxiv.org/abs/2305.20050) | Valutazioni intermedie oltre all'esito finale. | Controllare separatamente il valore assoluto, l'ordine degli operandi e lo spareggio. Un passaggio verbalizzato corretto non prova il meccanismo interno. |

## 2. Quale parte si può cambiare

I costi sono relativi a parità di modello e dati. Oltre ai pesi contano le attivazioni conservate, la precisione, i gradienti e lo stato dell'ottimizzatore. Le quantità della seconda colonna sono specifiche di V134 dove indicato. [Panoramica dei metodi con pochi dati](https://aclanthology.org/2026.tacl-1.17/).

| Meccanismo | Cosa varia | Uso e limite nel debugger |
|---|---|---|
| Aggiornamento completo | Tutti i pesi. V134 memorizza 630.167.424 valori perché ha una matrice di uscita separata. | Massima libertà e molte variabili da attribuire. Alto costo di memoria rispetto agli altri interventi. |
| [Aggiornamento selettivo](https://aclanthology.org/2024.findings-eacl.122/) | Una matrice, una testa, alcuni canali o i soli ultimi blocchi. Una proiezione completa in E2 ha 802.816 valori. | Controllo ideale per vedere quanto limita il rango 2. Occorre congelare veramente il resto e misurare gli effetti indesiderati. |
| [BitFit](https://aclanthology.org/2022.acl-short.1/) | Solo i termini di bias disponibili. | Pochi parametri. Il nostro Qwen ha bias in Q, K, V, ma non nella proiezione di uscita dell'attenzione scelta in E2. |
| [LoRA](https://arxiv.org/abs/2106.09685) | Due fattori A e B. Su una matrice 896 × 896 e rango 2, 3.584 valori complessivi. | Facile da disattivare, misurare e ricostruire. Il prodotto statico può essere sommato a W, con nuova verifica dopo eventuale arrotondamento. |
| [QLoRA](https://arxiv.org/abs/2305.14314) | Una LoRA addestrata attraverso una base congelata quantizzata a 4 bit. | Serve a ridurre la memoria occupata dalla base. Il GGUF F16 di E2 e il formato NF4 del lavoro originale sono distinti. |
| [DoRA](https://arxiv.org/abs/2402.09353) | Separa ampiezza e direzione del peso, con una modifica a basso rango della direzione. | Verifica se conviene modificare anche la scala delle righe. |
| [IA³](https://arxiv.org/abs/2205.05638) | Vettori appresi moltiplicano attivazioni selezionate. | Utile se vogliamo amplificare o attenuare segnali esistenti. Una scala fissa non riconosce da sola la regola del prompt. |
| [Adapter non lineare](https://proceedings.mlr.press/v97/houlsby19a.html) | Un piccolo modulo comprime, applica una non linearità e riespande il vettore. | Aggiunge capacità locale e calcolo a ogni passo. In generale richiede un motore che esegua il modulo. |
| [Prompt tuning](https://aclanthology.org/2021.emnlp-main.243/) e [prefix tuning](https://aclanthology.org/2021.acl-long.353/) | Vettori virtuali appresi all'ingresso o prefissi interni per l'attenzione. | Testano se basta orientare Qwen senza riscrivere il corpo. Occupano risorse di contesto. |
| [ReFT e LoReFT](https://arxiv.org/abs/2404.03592) | Si impara un intervento su rappresentazioni interne in determinate posizioni. | Il confronto più vicino al nostro debugger. Per il test libero il momento di intervento deve essere riconoscibile senza la risposta corretta. |

## 3. Come ricavare i valori

**Gradiente.** Si valuta quanto la risposta si discosta dal bersaglio, si propaga il segnale di errore e si aggiornano i parametri selezionati. In E2 AdamW modifica solo i due fattori. Con [MeZO](https://arxiv.org/abs/2305.17333) si possono invece stimare variazioni di un obiettivo tramite perturbazioni e passaggi in avanti. Rimane una ricerca iterativa.

**Algebra.** Se la modifica che cerchiamo è lineare e possiamo osservare l'ingresso X e la differenza desiderata D subito dopo il sito, possiamo risolvere X ΔWᵀ ≈ D. Il successo dipende da quante direzioni sono osservate, dal rumore e dalla qualità di D. In E2 la LoRA conosciuta produce un bersaglio interno coerente. L'esempio utile nel prompt modifica invece tutta la rete. Ridurre quell'effetto a una sola matrice di rango due è un problema più difficile. [In-Context Compilation](https://aclanthology.org/2026.findings-emnlp.983/) studia l'approssimazione dell'effetto del contesto con modifiche analitiche dell'attenzione. Il vincolo di rango e la centratura di E2 sono scelte nostre.

**Editing localizzato.** [ROME](https://arxiv.org/abs/2202.05262), [MEMIT](https://arxiv.org/abs/2210.07229) e [AlphaEdit](https://arxiv.org/abs/2410.02355) studiano come cambiare associazioni e conservare altre risposte. Sono precedenti per misurare l'interferenza. Correggere una conoscenza fattuale e applicare una regola Python a nuove formulazioni sono obiettivi differenti.

**Una rete che scrive i pesi.** Il preprint [SHINE](https://arxiv.org/abs/2602.06358) studia un'iperrete capace di produrre adattatori dal contesto. [Cache2LoRA](https://arxiv.org/abs/2610.24107) studia la conservazione di informazioni e il loro impiego in risposte diverse. Questi metodi spostano parte del costo sull'apprendimento del generatore degli adattatori. Sarebbero interessanti dopo aver collezionato molti esempi di modifiche interne riuscite e fallite.

## 4. Aumentare la capacità o usare meglio quella disponibile

- [Aggiungere blocchi](https://aclanthology.org/2024.acl-long.352/) consente di inizializzarli con contributo residuo nullo e poi addestrarli. Nel nostro caso un blocco completo indipendente vale circa 14,9 milioni di parametri. La sola aggiunta neutra riproduce inizialmente la funzione esistente.
- [Profondità ricorrente](https://arxiv.org/abs/2502.05171) significa riusare un blocco per più passi interni. Il lavoro citato addestra la rete a farlo. I loop provati sul nostro Qwen congelato sono un esperimento diverso.
- [Mixture of Experts](https://arxiv.org/abs/2101.03961) instrada il calcolo verso sottoinsiemi di parametri. Il Qwen di E2 è denso. Nel [disegno proposto](ipotesi-modello.png) il selettore sceglie fra piccoli adattatori. Questo non equivale a convertire tutto il modello in un MoE.
- [Recupero di esempi o documenti](https://arxiv.org/abs/2005.11401), test esterni e selezione delle proposte possono aiutare durante l'uso. Se non avviene alcun aggiornamento, togliendo il contesto il beneficio può sparire.
- Quantizzare significa ridurre i livelli disponibili per rappresentare i pesi. Per esempio [BitNet b1.58](https://arxiv.org/abs/2402.17764) usa anche valori negativi e zeri. Impostare ogni valore a +1 cancella le differenze decisive. Il nostro [controllo a pesi uniformi](ones.json) mostra l'effetto sul vocabolario.

## 5. Cosa proverei sul nostro modello

La LoRA addestrata ha portato le coppie che raggiungono il bivio da 4 a 29 su 32. Solo 7 superano il bivio in entrambi i versi. La [prova successiva su 120 richieste nuove](lettura/README.md) distingue **la capacità di costruire il codice** da **quella di seguire il vincolo**. Con il debugger sul più vicino restano corrette 2 coppie su 24, sul più lontano si passa da 0 a 10 su 12. Il segnale separa le regole ma il suo livello cambia con la formulazione. Prima di aumentare la profondità proverei a risolvere questo problema.

1. Misurare il segnale rispetto a una versione neutra della stessa domanda, senza indicare il vincitore. Preparare nuovi problemi dove nome della variabile, ordine di restituzione e ordine degli operandi cambiano indipendentemente. Chiedere anche `b if abs(b) < abs(a) else a`, che come `a if abs(a) <= abs(b) else b` privilegia il primo argomento. Una scorciatoia «primo implica sempre <=» qui fallisce.
2. Tenere identica la base e confrontare supervisione ordinaria, preferenze contrastive e distillazione da esempi verificati. Cambiare un fattore per volta. Successivamente confrontare a parità di supervisione una LoRA con un intervento sulle rappresentazioni e con una modifica selettiva della proiezione.
3. Separare le registrazioni con un effetto dimostrato su entrambi i lati. Tentare la scrittura inversa delle sole variazioni associate allo spareggio. Misurare se sopravvivono la forma del codice e le altre funzioni.
4. Promuovere l'esperimento solo se supera controlli e placebo sulle coppie complete, su compiti nuovi, con costo per risposta corretta misurato e senza passare al motore l'etichetta richiesta. Verificare su più gruppi indipendenti. Otto gruppi e due formulazioni sono insufficienti per una conclusione generale.

Questa è una proposta per la fase successiva. Le prove già eseguite e i loro limiti rimangono nel [rapporto E2](README.md).
