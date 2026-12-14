# E3c · Dove Qwen concentra l’attenzione durante la copia

**La testa 7 del blocco 16 si allinea alla posizione della lettera, ma non basta a trasferire la risposta.** Nei 12 prompt nuovi Qwen copia correttamente la lettera su CPU e Metal. Lo scambio di quella testa trasferisce il primo token del donatore in 1/12 casi, contro 0/12 del rumore. Il criterio causale preregistrato fallisce. Non è stato prodotto un nuovo modello autonomo.

Gli indici di blocco e testa partono da zero. Qwen originale e068c194d738e7a137fdc3f36f9352b67c24fde3d1f07f62fa408f5958bbae3a invariato, senza riaddestramento. [Protocollo](protocol.md), [diario](journal.md) e [audit](audit.json) conservano metodo, progressi ed esiti. Il nuovo esecutore gguf-e3c modifica soltanto le coordinate delle teste selezionate durante una ripetizione dell’ultimo token, mantenendo la storia precedente del ricevente.

## Attenzione osservata

La scoperta usa le vecchie lettere A..L, lo sviluppo le vecchie M..S. Sono dati già osservati. La conferma usa 12 prompt nuovi con una cifra irrilevante prima o dopo la lettera da copiare. Le lettere sono già note, cambia il contesto. Qwen supera 7/7 nello sviluppo e 12/12 nella conferma su entrambi i dispositivi. Le 12 sequenze nuove coincidono fra backend.

Misurati i pesi post-softmax di tutte le 336 teste nell’ultima query del prompt. La posizione della lettera è identificata dal suo token originale, verificando che sia unica. Il ranking usa la sola massa media di attenzione sui 12 casi di scoperta CPU. Le otto teste migliori sono nei blocchi 15..18. Ranking e candidati precedono gli interventi di sviluppo.

| Testa 16/7 su CPU | Massa media sulla lettera | Posizione della lettera come massimo |
|---|---:|---:|
| Scoperta | 82,17% | 12/12 |
| Sviluppo | 83,66% | 7/7 |
| Conferma con cifra irrilevante | 69,47% | 12/12 |

Questo allineamento identifica una sede di lettura candidata. I vettori di valore possono contenere informazione contestuale già trasformata dai blocchi precedenti. Non si può dedurre il ruolo di una testa dalla sola massa di attenzione. I controlli indipendenti on/off del tracer coprono 62 righe complete di logits, tutte con scarto nullo e nessun cambio del vincitore.

## Scambi, rumore e azzeramenti

Ogni testa ha 64 coordinate nel vettore dell’attenzione di 896 dimensioni. Il motore mantiene le altre coordinate realmente calcolate, sostituendo soltanto quelle selezionate. Per ogni gruppo esegue scambio dal donatore, rumore confinato alle stesse coordinate con norma dello scambio, azzeramento e ripristino neutro. I gruppi multilayer agiscono nella stessa ripetizione del token. Il controllo nativo verifica che tutti i siti richiesti siano stati effettivamente scritti.

Sono stati provati otto gruppi singoli e i gruppi cumulativi delle prime 2, 4 e 8 teste. Sullo sviluppo nessuno degli 11 gruppi trasferisce la risposta al donatore, su entrambi i dispositivi. La regola prefissata seleziona per parità il gruppo singolo 16/7. La scelta è stata pubblicata prima della conferma. Non sono stati aggiunti gruppi dopo averne visto gli esiti.

| Condizione | Trasferimenti | Rumore | Prime predizioni originali conservate dopo azzeramento |
|---|---:|---:|---:|
| Testa 16/7, sviluppo CPU/Metal | 0/7 | 0/7 | 7/7 |
| Otto teste insieme, sviluppo CPU/Metal | 0/7 | 0/7 | 7/7 |
| Testa 16/7, conferma CPU/Metal | 1/12 | 0/12 | 12/12 |

Gli interventi riguardano il primo token. Il seguito fino a EOS dopo ciascun intervento non è stato generato. Le colonne sugli azzeramenti non dimostrano quindi la conservazione di un’intera generazione modificata.

Lo scambio influenza comunque i logits. In sviluppo la testa singola sposta il margine verso il donatore di circa +3,30 contro +0,028 del rumore. Il gruppo di otto teste produce +5,26 contro +0,177 del rumore, con effetto netto circa +5,09 su entrambi i backend. La preferenza non attraversa la soglia del vincitore. In conferma la testa selezionata ha effetto netto +1,857, con un solo trasferimento. Perciò è sostenuto un contributo locale ai margini, senza sufficienza per la copia. Gli azzeramenti non mostrano necessità delle teste selezionate nei casi misurati.

Il ripristino neutro conserva sempre il vincitore. Sul gruppo selezionato, gli scarti massimi registrati sono 0,000170 CPU e 0,003506 Metal in conferma. La diversa modalità numerica fra prefill in batch e replay singolo impedisce di assumere identità esatta. Un controllo addizionale confronta il binario E3 precedente con quello E3c su quattro generazioni, identiche nei frames e nel testo. Gli scambi di una testa con il proprio stato hanno norma nulla e conservano il vincitore, con scarti riportati in native-checks.json.

## Che cosa mostrano i residui precedentemente registrati

L’analisi retrospettiva riapre tutti i 48 scambi della copia conservati in E3b sui vecchi sette casi T..Z. Lo scambio dell’intero residuo nei blocchi 20, 21, 22 e 23 trasferisce la prima lettera del donatore in 7/7 casi, contro 0/7 del rumore. Gli scambi dei residui 0..19 non trasferiscono la lettera in quei casi. I due backend coincidono.

Questi dati sono già osservati. Non costituiscono una nuova conferma né autorizzano a cambiare la selezione di E3c. Non dimostrano che l’informazione compaia soltanto nel blocco 20. La cache precedente resta del ricevente, quindi i blocchi successivi possono recuperare informazioni sulla lettera originale anche dopo uno scambio anticipato. Il risultato localizza una sufficienza d’intervento condizionata alla storia mantenuta.

## Esito e riproduzione

Il percorso più motivato da verificare è ora il rapporto fra lettura nelle teste 15..18 e rappresentazione trasferibile nel residuo 20..23, includendo i contributi dei feed-forward e della cache. Occorrono nuovi controlli causali per distinguere trasporto, trasformazione e recupero della lettera originale. Questa ulteriore prova non è stata eseguita.

Non è stato tentato un nuovo compilatore autonomo perché i criteri di sufficienza non sono superati e le query/key selezionate dipendono da molti blocchi precedenti. Il protocollo prevedeva una compilazione diretta soltanto per un circuito sufficiente nel primo blocco. Copiare le sole matrici delle teste selezionate lascerebbe da ricostruire gli ingressi che Qwen produce per esse. Nessuna decompilazione completa è dimostrata.

Il verificatore usa Python 3.11 o successivo e libreria standard.

    python3 -B -S -m research.e3c.audit

Per compilare il nuovo esecutore, con il progetto già configurato per llama.cpp, usare CMake sul target gguf-e3c. Le tracce grezze sono conservate in traces/e3c con hash e ricevute. La verifica della cache riapre quattro rapporti di intervento e sei di attenzione con esecuzione disabilitata. Una ricevuta di routing alterata è rifiutata. Quattro test verificano il disegno, i riferimenti, la ricomputazione dell’audit e il rifiuto di una selezione alterata.
