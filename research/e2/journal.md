# Diario E2

## Registrazione, 13 dicembre 2026

Il [protocollo](protocol.md) e le impronte del generatore sono su Gitea `67e07a4` e GitHub `1f297af`. Entrambi i riferimenti sono stati riletti dal server. Nuovo insieme di 248 richieste. V134 è la base comune. Nel confronto con l'originale cambiano i byte di `blk.23.ffn_down.weight` e la presenza di `output.weight` separato. Gli altri tensori corrispondono.

## Localizzazione di sviluppo

Catturate su CPU 96 richieste di fit e 32 di sviluppo con le due precedenze. Due istanti per 48 sedi. Per ciascuna richiesta di sviluppo, 48 sostituzioni con il vettore della regola opposta, 48 perturbazioni casuali di pari norma e una ripetizione neutra dopo il ripristino della cache. L'ultimo residuo scambiato riproduce il vincitore del donatore in tutti i casi. Nessun errore nelle 32 ripetizioni neutre. Il collaudo con un secondo processo e con callback spenta conferma i risultati di un esempio su CPU e Metal. Passati 6 test, incluso quello nativo.

Selezionata la proiezione `blk.14.attn_output.weight`, ingresso `kqv_out-14`, quindicesimo blocco contando da uno. In [sviluppo](dev-cpu.json) la sonda ordina 16 coppie su 16 e classifica 22 singole richieste su 32 a soglia zero. Il controllo sulle parole ordina il 75%, quello sui nomi il 50% includendo mezzo punto per parità. Cercando il massimo su 48 sedi si osserva anche il 100% al 95° percentile con etichette scambiate. Per questo la sola classifica delle sonde darebbe una falsa sicurezza.

Su tutte le 16 coppie lo scambio di questo ingresso muove il margine verso la regola del donatore in entrambe le direzioni. Spostamento medio +0,06153 logit, controllo casuale −0,00364, differenza +0,06516. Cambia il segno del margine solo 3 volte su 32. Nello strato 13 lo spostamento medio è −0,03402. Gli effetti di interventi separati non sono additivi. Nessun dato del test ha orientato la scelta. Le due LoRA useranno lo stesso sito.

## Calcolo dei pesi

Controllati i riferimenti `5cee237` su Gitea e `f864a67` su GitHub. Il fit ha registrato 1.403 stati relativi alle risposte, compresa la fine. La soluzione [diretta](direct-fit.json) ha conservato il 44,08% dell'energia della matrice trasformata del problema ridge con i primi due valori singolari. Questo numero non misura la qualità delle risposte. Il rilevatore di posizione apre sui 96 bivi di fit e su nessuno degli altri 1.307 stati di risposta dello stesso campione.

Prima del primo aggiornamento la verifica del percorso differenziabile ha bloccato una configurazione RoPE a coordinate alternate, con 542 vincitori su 1.403 corrispondenti. L'ispezione del backend fissato ha mostrato che Qwen2 usa NeoX, coppie fra le due metà di ciascuna testa. Dopo la correzione e la simulazione della cache K/V F16, 1.403 vincitori su 1.403 e 96 segni su 96 coincidono col nativo. Errore relativo all'ingresso del blocco scelto 0,0004001, scarto massimo del margine 0,001378. Nessun aggiornamento è stato eseguito sulla ricostruzione errata.

[Addestramento](trained-fit.json) eseguito su MPS dal GGUF V134 con il resto della rete congelato. Calcolati i tre checkpoint, stessa proiezione e stesso rango del metodo diretto. Prima della valutazione di sviluppo un controllo tecnico di caricamento di direct-1 ha eseguito anche il primo prompt di sviluppo, senza scegliere alcun candidato. I risultati registrati usano una sola esecuzione per candidato e richiesta. Definite due [analisi secondarie](secondary.md) su teste e ricostruzione inversa. I risultati di test non sono ancora stati aperti.

## Congelamento prima del test

Verificati `c67e8ef` su Gitea e `b2f749e` su GitHub. I [280 casi di sviluppo](development.json) coprono la base e sei candidati su 40 richieste ciascuno. La regola lessicografica registrata sceglie la prima scala diretta (0,5) e il secondo checkpoint addestrato (64 passi). La prima scelta è in parità con scala 1 su tutte le tre metriche, anche se la seconda ottiene una singola funzione riuscita in più. Il secondo checkpoint pareggia col terzo. Nessun cambio al criterio.

V134 e il diretto scelto risolvono 0/32 richieste di parità e 0/16 coppie in sviluppo. L'addestrato risolve 17/32 richieste ma solo 1/16 coppie. Tutti i candidati risolvono gli otto controlli. Con il prefisso imposto la sonda di posizione condizionale riconosce il bivio dei due campioni di collaudo, ma nella generazione libera gli errori precedenti possono impedirle di intervenire.

Nella [scomposizione per testa](heads-dev.json) il massimo effetto positivo medio è della testa 1 (indice da zero), +0,03059 logit. Scambiando insieme le 14 teste si osserva +0,06165. Lo scarto massimo fra implementazione differenziabile e nativa per margini base e con scambio completo è 0,001109. La testa 1 viene bloccata per la rilettura esplorativa.

[Impronte del congelamento](seal.json) e [pesi esportabili](weights.json) fissati prima di aprire il test. SHA-256 della ricevuta `bdd239598804a8c6a49a0eef57d954c59d682932ea520252fd5f5f6b4af0c041`. Le copie GGUF si possono ricostruire con la libreria standard usando `python3 -m research.e2.adapter research/e2/weights.json destinazione`.

## Primo riscontro indipendente dal fit

Apertura dopo la conferma remota del congelamento, Gitea `0d960b5` e GitHub `21d3b00`. Il [test Metal di localizzazione](test-metal.json) conta 64 richieste, con 3.072 scambi, altrettanti controlli casuali e 64 ripetizioni neutre. Nel blocco 14 l'ordine della sonda è corretto per 32/32 coppie e il segno per 60/64 singole richieste. Il verso causale concorda in entrambi i lati solo per 16 coppie su 32. Con riferimento esplicito alla variabile lo scambio concorda in 14/16 coppie, con l'ordinale in 2/16. I testi differiscono anche in altri dettagli. Effetto medio prima del placebo +0,01163 logit, con solo due attraversamenti dello zero.

Nel blocco 15 l'effetto sul test Metal concorda in tutte le 32 coppie. In sviluppo accordava solo in 6/16. Questa osservazione successiva alla selezione non autorizza a riusare i dati per sostituire il sito scelto. La base nativa V134, sia CPU sia Metal, ha risolto 4/64 richieste di vicinanza, zero coppie, 0/16 richieste di lontananza e 15/16 controlli. La funzione di controllo fallita include una chiusura Markdown in più. Il criterio sintattico era stato fissato prima del test.

## Confronto delle due LoRA e percorso inverso

Verificati `9bf5ca9` su Gitea e `8a7be24` su GitHub. I due metodi principali danno gli stessi token su CPU e Metal per 96 richieste su 96 ciascuno. Sul compito vicino la LoRA addestrata risolve 36 funzioni e 7 coppie, la diretta 3 funzioni e 0 coppie. I sette guadagni si concentrano in quattro gruppi di nomi e nella formulazione ordinale. Sul compito lontano nessuna coppia riesce con le due LoRA. Le copie di Qwen originale e V134 non sono intercambiabili.

Dai 112 confronti nativi con e senza LoRA addestrata si ottengono [8.777 stati](inverse-fit.json) contando anche i token di prompt. Gli ingressi della proiezione sono identici fra i due percorsi. La matrice ha rango numerico 896. Una pseudoinversa troncata a 1e-6 e la riduzione a rango due ricostruiscono una LoRA con errore relativo sul prodotto 4,003 × 10⁻⁶ e sullo spostamento dei 64 stati tenuti da parte 1,417 × 10⁻⁷. Sulle 40 richieste di sviluppo, [CPU](inverse-cpu.json) e [Metal](inverse-metal.json) confermano 40 sequenze libere identiche e 496 vincitori su 496 su percorso forzato per dispositivo. Logits diversi fino a 0,003791 e 0,009841 rispettivamente. Questo verifica la ricostruzione di una modifica nota da osservazioni interne, con errori del modello inclusi.

[Traccia completa](paths.json) su due richieste di sviluppo, cinque configurazioni e due dispositivi. Le 280 righe hanno scarto nullo col tracing acceso e spento. Sommando alla LoRA il suo negativo si ripristinano tutti i 56 vincitori del riferimento nei due replay per dispositivo aggregati, con residui numerici fino a 0,007946. Gli [adattatori inversi](inverse-weights.json) comprendono la ricostruzione e la correzione di segno opposto da applicare insieme alla LoRA originale. Le [illustrazioni](illustrazione.md) distinguono modello esistente e ipotesi futura.

## Chiusura delle prove native

Verificati `96382c8` su Gitea e `c658e2d` su GitHub. I nove bracci completano 848 richieste per dispositivo. La generazione libera coincide per 846 casi tra CPU e Metal. Le due differenze riguardano il Qwen originale e il placebo diretto. Nessuna in V134, nelle due LoRA reali o nelle loro varianti condizionate. Riletti 779.431.680 confronti di logits su 5.130 posizioni forzate fra CPU e Metal. Massimo scarto assoluto 0,035899, zero vincitori diversi. Sul test il blocco 14 ordina 32 coppie su 32 su entrambi, con 59/64 classificazioni corrette su CPU e 60/64 su Metal, 16/32 scambi concordi su entrambi. La testa 1 selezionata in sviluppo dà un effetto positivo medio di 0,02295 logit nella ricostruzione differenziabile, superiore all'effetto di tutte le teste scambiate insieme. È un indizio di compensazione da approfondire.

[Verifica portabile](verify.py) e [mappa interattiva](atlas.html) controllate localmente. In Chrome senza rete, provati per ciascuna delle quattro dimensioni richieste 560 combinazioni di versione, lato, dispositivo, metrica e token, oltre a 576 combinazioni di scambio. Sono state controllate anche pausa e selezione delle teste.

## Controllo aggiuntivo con valori tutti uguali

Prova separata dopo la verifica primaria su tre richieste di fit. [Risultati](ones.json). Con tutti i 630.167.424 valori memorizzati a 1, CPU restituisce punteggi identici, con token 0 scelto come primo massimo. Su Metal si osservano valori infiniti nella prima uscita FFN campionata anche con pesi salvati interamente in F32. Il formato di memorizzazione non garantisce da solo la precisione degli intermedi. La sola matrice di uscita uniforme basta per rendere uniforme la distribuzione su entrambi i dispositivi. Impostando a 1 solo i 3.584 valori della LoRA l'uscita resta differenziata. Le copie di prova sono state eliminate automaticamente, V134 è rimasto invariato.

## Diagnosi numerica e verifica portabile

Controllati `00a5f7b` su Gitea e `f0c34aa` su GitHub. Da archivi Git separati, Python 3.12.9 e 3.14.2 con la sola libreria standard confermano i conteggi di E2. I sei GGUF rigenerati, compresi i due placebo, coincidono byte per byte con quelli della prova. Al primo controllo su un archivio ridotto mancava il modulo del lettore GGUF per un test di formato. Ripetuto includendo il lettore presente in entrambi i repository. La verifica del risultato principale funzionava già senza quel modulo. I 1.307 test Python e i 5 nativi passano prima dell'estensione diagnostica.

Un [controllo successivo](uniforme.md) usa gli stessi 62 ID con prefissi iniziali di lunghezza 1, 8, 9, 16, 17 e 62. Con 16 si ottengono 47 righe di logits uniformi e finite. Con 17 tutte le 46 righe contengono NaN. Lo strumento registra lo stesso numero di valori non finiti con e senza osservazione. L'uscita di SwiGLU del primo blocco vale 802.816. Modificando solo la proiezione ascendente per portarla a 62.720 il calcolo del prompt completo rimane finito. A 65.856 ricompare il problema Metal. L'ipotesi di precisione ridotta è coerente con i sorgenti della revisione fissata. Sono state replicate le 13 configurazioni iniziali e aggiunte le quattro relative alla soglia 16/17. I dati sono in [precision.json](precision.json).

La [ricevuta di chiusura](closure.json) comprende 71 file, inclusi i dati, il codice delle prove e la mappa. SHA-256 `964ede1af3e9b605babe31c9c4ecbdfd316fcfd10570cdf09c219c97802002dc`. Aggiunte verifiche della soglia, della probabilità uniforme, delle differenze per formulazione e delle aperture del rilevatore. 21 test E2 superati in ambiente completo. Nessuna riscrittura del protocollo o dei risultati già registrati.

## Prova esplorativa del selettore

Confermati `690c622` e `62baa77`. Da archivi separati dei due rami remoti, Python 3.12.9 e 3.14.2 completano la verifica delle 71 impronte e ricostruiscono tutti e sei gli adattatori. Con la sola libreria standard passano 14 test E2, 7 sono riservati ad ambienti con dipendenze o modelli. Con le dipendenze e i modelli, l'intero progetto supera 1.309 test Python e 5 nativi.

L'esame degli errori rivela 24 risposte della LoRA addestrata che si possono riparare nel testo invertendo l'inclusione al confronto. Definita una [prova successiva e separata](lettura/protocol.md) che utilizza le due sonde del fit di E2 e la LoRA congelata. Le 96 richieste già viste servono alla diagnosi. Prima di generare risposte su 120 ulteriori richieste ho fissato dati, regole e coefficienti nella [ricevuta](lettura/frozen.json) con SHA-256 `353ee6d7d896a5e4c47d632c17fd31c006ae7a87db0f9129755626418843ce85`.

## Lettura durante la generazione

Conferma remota della registrazione su Gitea `dfda0bc` e GitHub `436628b`. Il primo tentativo sul test noto ha arrestato entrambi i dispositivi prima di salvare una risposta. Il debugger esegue il prefill in blocchi da 64, quindi il primo prompt di 71 token produce due eventi da 64 e 7, mentre il collaudo di sviluppo da 63 ne produceva uno. Conservati gli errori e le intestazioni iniziali. Corretto il controllo per confrontare tutti i byte e il numero di blocchi effettivi. Entrambi i rami usano lo stesso debugger. L'esecutore E2 a 512 token viene ripetuto a parte come controllo. Decisione, soglie, campioni e checkpoint restano congelati.

[Primo risultato Metal sui dati già visti](lettura/old-metal.json). Le 96 generazioni di riferimento coincidono con quelle pubblicate, anche con la diversa suddivisione del prefill. La sonda abbinata alla LoRA addestrata porta le funzioni vicine da 36 a 55 e le coppie da 7 a 24. Recupera 24 funzioni e ne perde 5. Sul lontano si passa da 0 a 4 coppie e rimangono corretti 16 controlli su 16. L'idea è nata da questi problemi, quindi non sono una conferma indipendente. I [96 stati di fit](lettura/fit-x.json) consentono di ricontrollare le equazioni della sonda senza NumPy. Sei test aggiunti, compresi corruzione delle osservazioni, scambio dell'ordine e raggruppamento.

## Risultato sui nuovi casi

Verificati `9da5b88` su Gitea e `8c1efdb` su GitHub. Conclusi [CPU](lettura/new-cpu.json) e [Metal](lettura/new-metal.json). Le 96 richieste già viste e le 120 nuove coincidono fra dispositivi per le cinque politiche, incluse le sequenze di token. La generazione di riferimento è identica anche cambiando la dimensione del blocco di prefill. Per le prime dieci richieste nuove di ciascun dispositivo l'uso diretto della sonda coincide con la ricostruzione dai due percorsi. Nessuna modifica persistente dei pesi.

Sulle 24 coppie standard nuove il risultato principale rimane a 2/24, con una coppia guadagnata e una persa. Sulle 12 coppie lontane sale da 0 a 10. Sulle 12 invertite rimane 0 e i 24 controlli restano corretti. I dati mostrano due limiti separati. La sonda ordina tutte le 24 coppie standard nel verso corretto, ma classifica a soglia zero solo 26 singoli casi su 48. Sui 24 prefissi invertiti entrambe le continuazioni preservano il verso di confronto sbagliato. Queste ultime diagnosi sono successive alla lettura dei dati. Nessuna ricalibrazione. [Audit](lettura/report.json) con SHA-256 `5620939674541d55886bc4162ae2e2d96404b3b2563f6ce5ee7c319244dd0281`.

## Controllo conclusivo

Confermati `92090fd` e `80eef93`. Verifiche da archivi Git distinti, con Python 3.12.9 e 3.14.2 senza pacchetti esterni. Sia il rapporto principale sia la prova aggiuntiva coincidono sui due server. Le sei esportazioni locali e quelle rigenerate dai due cataloghi pubblici coincidono byte per byte. L'esempio singolo del [rapporto aggiuntivo](lettura/README.md) su CPU cambia il token 861 in 2604, con testo finale `dawn if abs(dawn) >= abs(mist) else mist`.

Passati 28 test E2 con i modelli, 1.316 test Python complessivi e 5 test nativi. Riesaminati tutti i logits a prefisso imposto. SHA-256 dell'[analisi fra dispositivi](backend.json) `34c7a2ee3f199d7141e5d412731a707e67711f1a0f29d09b30a0347af140b453`. Le impronte di Qwen originale e V134 corrispondono alla registrazione. Eliminati i file di collaudo grafico e le catture temporanee preliminari, conservando i dati grezzi necessari alle verifiche. La [panoramica dei metodi](metodi.md) include i risultati negativi e i prossimi controlli da considerare.

## Controllo della mappa su telefono

Confermati `39536ca` e `3efcaff`. Nel primo controllo Chrome poteva usare una finestra effettiva più grande della larghezza richiesta. Con un riquadro di 390 pixel esatti è emerso che il menu della metrica superava di circa 31 pixel il bordo. La [versione aggiornata](mappa/qwen.html) cambia solo la disposizione dei comandi e la spaziatura per telefono. La [copia originale](atlas.html) rimane vincolata alle impronte della ricerca.

Verificati 18 valori di larghezza da 320 a 1.220 pixel. Nei riquadri da 320, 390, 491, 736 e 1.220 pixel controllati tutti i 560 passaggi e i 576 stati di scambio per larghezza, oltre a pausa e testa selezionata. Il controllo `python3 -B -S -m research.e2.mappa.build --check` verifica l'identità della sorgente e la sola aggiunta di CSS.
