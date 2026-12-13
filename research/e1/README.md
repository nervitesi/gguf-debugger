# E1 · Che cosa cambia quando si scrivono i pesi dalle attivazioni

13 dicembre 2026 · [Protocollo registrato](../../experiments/e1-minimal-pairs-protocol-v2.json) · [Diario](../2026-12-13-e1-fresh24.md) · [Verifica finale](closure.json)

**Decisione. Tenere V134 come riferimento.** I due GGUF modificati sui soli obiettivi funzionano e rispettano i vincoli sui dati sorgente. Sui nomi esclusi dal calcolo perdono 160 esempi e ne recuperano 101. L'intervento congiunto su obiettivi e controlli fallisce già nella simulazione della matrice di uscita. Il verdetto registrato è `control_regression`.

Il risultato tecnico è riproducibile. Dalle attivazioni finali di V134 e dalle righe scritte nei due GGUF si ritrova il token scelto in **261 passi su 261** con lo stesso input. Questo permette di localizzare la prima deviazione, senza assumere di conoscere le attivazioni generate su una continuazione diversa.

## Un errore che si può seguire fino ai pesi

Le due richieste T4P1 vogliono il numero più vicino a zero fra `c1` e `c2`. A parità di valore assoluto, una privilegia il primo argomento e l'altra il secondo. Fino al settimo token le due generazioni seguono il riferimento. All'ottavo si decide quale operatore inserire.

| Richiesta | Corretto | V134 | GGUF T da A | V134 con esempio |
| --- | --- | --- | --- | --- |
| Preferire il primo | `<=` | `<` | `<=` | `<=` |
| Preferire il secondo | `<` | `<` | `<=` | `<` |

Con `c1 = 3` e `c2 = −3` la prima funzione deve restituire 3 e la seconda −3. Il GGUF modificato restituisce 3 in entrambi i casi.

Abbiamo misurato la differenza fra il logit della riga 2651 (` <=`) e quello della riga 366 (` <`). Un valore positivo favorisce `<=`. Per ciascuna riga, la variazione si calcola sommando i 896 prodotti fra attivazione e variazione del peso.

| Richiesta | Margine nativo prima | Variazione di `<=` | Variazione di `<` | Margine nativo dopo |
| --- | ---: | ---: | ---: | ---: |
| Preferire il primo | −0,560 | +1,339 | −0,156 | +0,935 |
| Preferire il secondo | −0,701 | +1,346 | −0,209 | +0,854 |

Le cinque coordinate con il maggior contributo assoluto al cambiamento sono le stesse nei due casi. La [scomposizione](contrast.json) mostra i contributi positivi e negativi e i valori prima e dopo. Si osserva lo spostamento della preferenza per un simbolo. La regola richiede che questa preferenza cambi in funzione della richiesta.

## Risultato primario registrato

La base è V134, derivata da Qwen2.5-Coder-0.5B-Instruct con matrice di uscita F16 separata. Il corpo del modello resta invariato. Si usano 80 richieste Python, di cui 16 coppie troncamento e divisione per difetto, 16 coppie sui pareggi e 16 controlli di divisione per eccesso. Ciascuna famiglia ha otto insiemi di nomi e due formulazioni per insieme. Le due metà A e B usano nomi diversi. Una modifica calcolata su A si valuta su B e viceversa. I controlli `ceil` non entrano mai nel calcolo.

Il [congelamento](freeze.json) precede le [160 catture CPU](captures.json), una ordinaria e una con esempio per ogni richiesta. Per verificare una risposta di riferimento si impone al modello il prefisso corretto a ogni passo. Una sequenza è esatta se il token di punteggio massimo coincide sempre con il riferimento, compreso il token finale. Una coppia riesce solo se entrambe le sequenze sono esatte.

| Variante | Sequenze esatte / 80 | Divisioni / 16 | Pareggi / 16 | Coppie / 32 |
| --- | ---: | ---: | ---: | ---: |
| V134 | 6 | 0 | 1 | 1 |
| TC, obiettivi e controlli | 4 | 0 | 0 | 0 |
| T, soli obiettivi | 6 | 0 | 0 | 0 |
| Placebo di seme 0 | 4 | 0 | 0 | 0 |
| Placebo, almeno un seme su cinque | — | 0 | 1 | 1 |
| V134 con esempio | 43 | 1 | 16 | 17 |

Per il placebo di confronto occorre che lo **stesso seme** risolva entrambi i membri. L'aggregazione sui cinque semi è definita a livello di coppia. Non è un singolo modello. Il placebo conserva la norma della variazione di ogni riga e usa direzioni che annullano l'effetto sulle attivazioni sorgente.

Le quattro soluzioni lineari superano i controlli in F64 con residuo massimo inferiore a 8,2 × 10⁻¹⁴ e norma massima di riga inferiore a 2,71. TC recupera D6P1-trunc e D6P2-trunc, due formulazioni dello stesso insieme di nomi. Perde tutti i **4 controlli appaiati prima corretti**, il 100% contro il limite del 10%. Contando solo i controlli legati ai bersagli recuperati si sarebbero osservate zero perdite. Nessuno dei 16 controlli `ceil` era esatto nella base, quindi non si può stimarne la conservazione con questo criterio.

Il confronto esatto unilaterale di McNemar per TC contro la base e contro il placebo ha zero coppie guadagnate e una persa, con p = 1 in entrambi i casi. Anche raggruppando le formulazioni per famiglia e nomi, i due test danno p = 1. Le osservazioni sono correlate. [Risultati registrati](analysis.json) · [Ricalcolo indipendente](summary.json)

## Perché il miglioramento locale scompare

| Pareggi con entrambe le scelte corrette | V134 | TC | T | Placebo 0 | Con esempio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Operatore giusto se si impone il prefisso | 2 | 12 | 0 | 2 | 16 |
| Entrambe le risposte arrivano al bivio senza errori precedenti | 4 | 0 | 2 | 3 | 16 |
| Entrambe arrivano al bivio e lo superano | 1 | 0 | 0 | 0 | 16 |

I denominatori sono sempre 16. Nella variante TC 31 delle 32 richieste sui pareggi deviano già al primo token. I sei percorsi esatti della base vengono tutti persi. In ciascuno, la riga 320, uno spazio seguito da `(`, supera il token corretto il cui logit era invariato. I quattro successi di TC si riferiscono a richieste precedentemente errate.

La [ricostruzione della riga 320](decisions.json) collega l'aumento alla soluzione calcolata su A. Tutti i 24 incrementi richiesti per quella riga provengono da passaggi di divisione con troncamento. Gli altri stati vincolano il risultato anche quando l'incremento è nullo. La pseudoinversa ricostruisce i coefficienti della variazione con scarto massimo inferiore a 3 × 10⁻¹³. Questa attribuzione numerica dipende dalla soluzione scelta. Non dimostra che un singolo neurone sia responsabile della regola.

## Esportazione e controlli nativi

Il [piano secondario](secondary.md) è stato fissato dopo il verdetto primario e prima di arrotondare o generare risposte libere. Ogni riga dispone di una sola ricerca fra le celle F16 adiacenti con limite di 30 secondi e 2.000 nodi. Si controllano anche la norma, gli effetti fuori bersaglio, i vincitori protetti e il margine minimo. Una sola riga senza soluzione valida esclude la matrice intera.

| Calcolo | Stati | Righe valide | Senza soluzione nel tempo | Esportazione |
| --- | ---: | ---: | ---: | --- |
| [TC su A](rounding/edit_TC_on_A.json) | 765 | 16/25 | 9 | No |
| [TC su B](rounding/edit_TC_on_B.json) | 755 | 18/26 | 8 | No |
| [T su A](rounding/edit_T_on_A.json) | 627 | 21/21 | 0 | Sì |
| [T su B](rounding/edit_T_on_B.json) | 619 | 22/22 | 0 | Sì |
| [Placebo su A](rounding/placebo_on_A.json) | 765 | 17/25 | 8 | No |
| [Placebo su B](rounding/placebo_on_B.json) | 755 | 17/26 | 9 | No |

Sono valide **111 righe su 145**. Il risolutore segnala 61 ottimi e 50 soluzioni valide senza prova di ottimalità. Per 34 righe il tempo termina senza una soluzione accettabile.

Una soluzione valida entro il limite non richiede una prova di ottimalità. Un timeout senza soluzione valida non dimostra l'impossibilità matematica. Per le matrici escluse si conservano le ricevute di riga. Solo per quelle ammissibili è disponibile la matrice completa per il controllo numerico indipendente. [Audit delle 145 righe](rounding/audit.json)

Per ciascuna copia T sono stati confrontati i byte del GGUF, l'identità delle attivazioni finali e i logits con tracing acceso e spento. Ogni copia ha eseguito 178 processi nativi su 89 contesti. I 73 contesti protetti originali comprendono 38 contesti CPU e 35 Metal, per un totale di 277 stati. I 16 contesti sorgente aggiuntivi usano CPU. I due backend coprono gli stati previsti dal protocollo, senza confronto incrociato sulle 80 richieste libere.

| Copia | Celle cambiate | Stati sorgente aggiuntivi | Deriva massima misurata | Margine minimo |
| --- | ---: | ---: | ---: | ---: |
| [T su A](native/edit_T_on_A.json) | 18.810 | 350 | 0,000989914 | 1,098824 |
| [T su B](native/edit_T_on_B.json) | 19.699 | 342 | 0,000989914 | 1,098787 |

Le attivazioni finali e i logits delle coordinate non modificate sono identici bit per bit a V134 a parità di input. Nessuna differenza fra tracing acceso e spento. I due file mantengono la dimensione di V134, 1.275.142.752 byte ciascuno. La scrittura di poche righe conserva la struttura originale del GGUF.

## Generazione libera su CPU

Tutte le risposte usano scelta greedy, quattro thread, contesto 512 e budget di 64 token. I 160 completamenti registrati effettivi comprendono 80 della base e 40 per ciascuna delle due copie T. Le altre 160 possibilità del piano non sono state eseguite perché le quattro matrici corrispondenti non hanno superato la conversione F16. Le 80 generazioni con esempio sono un approfondimento esplorativo separato. Nessuna generazione libera è stata ripetuta.

Le colonne seguenti distinguono i casi numerici dalla risposta completa. Una funzione è riuscita se supera tutti gli esempi primari e di stress con il tipo richiesto. Per una risposta completa si richiede anche il token di fine entro il budget. Il valutatore estrae la prima funzione e interpreta un sottoinsieme limitato di espressioni Python. Il testo ulteriore è controllato a parte.

| Metrica | [V134](free/base.json) | [Due copie T](candidates/edit_T.json) | [V134 con esempio](free/in_context.json) |
| --- | ---: | ---: | ---: |
| Esempi primari su 480 | 277 | 252 | 436 |
| Esempi di stress su 384 | 193 | 159 | 348 |
| Totale su 864 | 470 | 411 | 784 |
| Funzioni riuscite su 80 | 13 | 10 | 70 |
| Risposte complete su 80 | 10 | 8 | 70 |
| Coppie con entrambe le risposte complete su 32 | 1 | 0 | 25 |
| Sequenze esatte con fine su 80 | 6 | 6 | 43 |
| Risposte interrotte al limite su 80 | 28 | 20 | 0 |
| Token generati, inclusa la fine | 2.896 | 2.507 | 1.406 |
| Token elaborati, incluso il prompt | 8.872 | 8.483 | 12.278 |
| Chiamate di decodifica, incluso il prompt | 2.966 | 2.577 | 1.534 |

La [copia da A](free/edit_T_on_A.json) è stata provata esclusivamente su B e passa 192/432 esempi contro 218 della base. La [copia da B](free/edit_T_on_B.json) è stata provata esclusivamente su A e passa 219/432 esempi contro 252 della base. Sono due GGUF distinti. Si aggregano predizioni fatte sempre sulla metà esclusa. Le risposte complete cambiano per sette guadagni e nove perdite. Per le copie si osserva un errore sintattico. Nessun esempio resta senza valutazione.

La modifica T cambia 65 risposte, 21 già al primo token. I 946 stati a prefisso condiviso fra risposte libere mostrano zero variazioni fuori dalle righe modificate. Il lavoro misurato diminuisce del 4,4% in token elaborati, ma diminuiscono anche gli esempi superati. Non sono state misurate latenza o energia.

### Controllo delle previsioni

- Il [ricalcolo con lettore GGUF separato](paths.json) copre 329.397.248 logits originali su 2.168 posizioni. Il massimo errore assoluto è inferiore a 0,000002426. Nessun vincitore cambia rispetto ai logits nativi.
- Sui 1.084 stati ordinari, la previsione in F64 e quella ottenuta dalle righe F16 esportate coincidono per tutti i token vincenti della variante T. Il peggioramento era già presente prima dell'arrotondamento.
- La [copia da A](predictions/edit_T_on_A.json) arriva a 136 posizioni con input identico al percorso imposto. La [copia da B](predictions/edit_T_on_B.json) ne raggiunge 125. Tutti i 261 token previsti coincidono con quelli scelti dal GGUF. Errore massimo sui logits modificati inferiore a 0,00000175. Il confronto include la decisione al primo scarto e si ferma prima di usare input differenti.

### Controesempi dopo il test registrato

La [griglia supplementare](check_functions.json) usa 63 valori per argomento, da −16 a 16 e intorno a potenze di due fino a 2¹²⁷. Esclude il divisore zero. Sono 314.496 valutazioni per gruppo di 80 risposte. La griglia è stata scelta dopo aver visto due espressioni sospette. È una ricerca di controesempi, separata dal verdetto registrato.

Con `(0, −1)` le funzioni T1P1-tie_second e T6P2-tie_second della base restituiscono −1 invece di 0. La prima usa il minimo numerico per scegliere fra numeri di segno opposto. La seconda usa una combinazione di `and` e `or` che scarta lo zero perché è falso in un'espressione booleana.

| Criterio successivo | V134 | Due copie T | V134 con esempio |
| --- | ---: | ---: | ---: |
| Risposte complete che superano anche la griglia | 8 | 8 | 70 |
| Risposte complete senza righe aggiuntive | 8 | 8 | 43 |
| Coppie complete senza righe aggiuntive | 1 | 0 | 17 |
| Esempi superati sulla griglia | 173.177 | 160.257 | 290.283 |

Delle otto risposte della base che superano anche la griglia, le copie T ne conservano una sola. L'uguaglianza del totale nasconde sette successi persi e sette recuperati. Il superamento di un insieme finito di casi non garantisce la correttezza universale.

### Quanto aiuta un esempio

V134 riceve la soluzione della **stessa regola** su altri nomi nella metà opposta. Si recuperano 341 esempi e se ne perdono 27. I dieci successi completi originali rimangono tutti corretti. Se ne aggiungono sessanta. Fra le 70 risposte complete, 27 includono righe dopo la funzione. In 69 casi l'espressione ha la stessa struttura sintattica del riferimento. Le dieci richieste ancora irrisolte sono tutte divisioni.

Il prompt più lungo aumenta del 38,4% i token elaborati, anche se le risposte contengono meno token. L'esempio aiuta a riusare uno schema sui compiti già osservati. Non dimostra apprendimento permanente, capacità su istruzioni nuove o maggiore efficienza complessiva.

## Come verificare

In un checkout pulito, da Python 3.11 in poi, bastano i file pubblici e la libreria standard. Eseguire i comandi dalla radice del progetto. Il primo verifica l'intera fase. I successivi mostrano i confronti separati.

```sh
python3 -B -S -m research.e1.closure
python3 -B -S -m research.e1.verify
python3 -B -S -m research.e1.candidates edit_T
python3 -B -S -m research.e1.contrast
```

Il [collaudo in laboratorio](validation.json) ha verificato le impronte di 2.766 file. Le ricette F16 riscaricate da Gitea producono in anteprima gli stessi SHA-256 dei GGUF salvati. Sono passati tutti i 1.288 test Python e i 5 test nativi.

Il controllo pubblico verifica le impronte del protocollo, ricostruisce le coppie dalle sequenze, riconta gli esempi dai programmi, controlla le esclusioni e confronta le decisioni previste e osservate. Le ricevute non sostituiscono i binari originali per il ricalcolo dei tensori o delle singole soluzioni di arrotondamento. Sono disponibili il [protocollo corretto](../e1-v2.md), l'[audit delle catture](audit.json), le [soluzioni lineari](solutions.json) e il [piano per la generazione libera](free-plan.json).

Nel laboratorio, Gitea conserva anche le righe F16 esatte in due archivi JSON. Impostando `V134` sul GGUF originale, i seguenti comandi ricalcolano in memoria le impronte delle copie. L'eventuale opzione `--output` richiede una nuova destinazione su un volume Darwin compatibile con le copie a scrittura differita. L'originale resta intatto.

```sh
python3 -B -S -m research.e1.patches edit_T_on_A "$V134"
python3 -B -S -m research.e1.patches edit_T_on_B "$V134"
```

| File | SHA-256 |
| --- | --- |
| V134 | `28624c758aecf79f32ed6c796ca372440b9e93e606bb46788f96ea454f7c9c3d` |
| T da A | `23b531ccad2cc4449509e3e7db257c4434c58120e98b1ca3d4faa7341cbe188b` |
| T da B | `8a134e4593265c84e6cbe02ee9e4ef9d07a25a4c98e6f9b87e6cd222af5a43db` |

## Decisione per il seguito

Conservare il debugger per localizzare il primo errore e prevedere l'effetto numerico di una modifica. Mantenere entrambe le copie come risultati di ricerca. Evitare di scegliere una copia in base alle risposte delle due metà già valutate.

Se si apre una nuova fase, la domanda più utile è se si possa modificare la preferenza fra due operatori **solo quando cambia l'istruzione**, preservando il prefisso che porta al bivio. Servono nuove coppie, nomi e formulazioni indipendenti, con una misura separata del prefisso, del bivio e della funzione completa. Il confronto con un esempio risolto resta un controllo utile, includendo il costo del prompt e il vincolo di formato. E1 e [Fresh24](../fresh24/README.md) rimangono chiusi.
