# Il debugger può scegliere l'operatore da un'attivazione?

**Il segnale separa le due regole se confrontiamo una coppia. La soglia fissata per scegliere da una sola domanda dipende troppo dalla formulazione.** Sui problemi nuovi del più vicino a zero la LoRA con e senza selettore risolve le stesse quantità, 2 coppie su 24. Sul più lontano il selettore sale da 0 a 10 coppie su 12. Il modello non viene promosso.

[Risultati principali di E2](../README.md) · [Piano e limiti](protocol.md) · [Registrazione](frozen.json) · [Risultati completi](report.json)

## Come nasce la prova

La LoRA addestrata in E2 sbaglia 28 funzioni su 64 per il compito del più vicino. In 24 di queste sbaglia esattamente i 12 casi con numeri opposti di uguale magnitudine e diversi da zero. Sapendo quali funzioni falliscono, invertire `<` e `<=` nei loro testi ripara tutte e 24. Le funzioni passerebbero da 36 a 60 su 64 e le coppie da 7 a 29 su 32. Questo è un calcolo a posteriori che usa le risposte corrette.

Abbiamo fissato un [selettore](policy.py) indipendente dall'etichetta del problema. La piccola LoRA addestrata rimane attiva durante tutta la risposta. Il debugger legge il vettore `kqv_out-14` immediatamente prima della proiezione modificata. Due sonde calcolate sui dati di fit hanno compiti distinti.

1. Un rilevatore controlla se siamo al punto di scelta. Deve avere punteggio almeno 0,5 e il vincitore del modello deve essere uno dei quattro token di confronto previsti.
2. Una sonda legge quale argomento ha la precedenza. Se il punteggio è positivo sceglie l'operatore inclusivo, se negativo lo stretto. Conserva la direzione maggiore o minore proposta da Qwen. Può cambiare **un solo token**, poi il modello completa la risposta.

Il programma riceve solo il prompt. Non vede l'altra metà della coppia, la famiglia, il testo di riferimento o il risultato dei test. La corrispondenza tra segno e inclusione è una scelta umana adatta a una specifica forma del codice. Il selettore è un componente esterno.

## Risultati separati

Le 96 richieste già viste hanno suggerito l'ipotesi. La [registrazione dei 120 problemi nuovi](frozen.json) è arrivata sui due server prima della loro esecuzione. Le coppie di ogni riga sono complete su entrambi i lati. Per le righe di controllo si contano funzioni singole. Le prove su [CPU](new-cpu.json) e [Metal](new-metal.json) danno le stesse sequenze di token per tutte le politiche.

| Problemi nuovi | LoRA sola | Con sonda | Segno invertito | Sempre stretto | Sempre inclusivo |
|---|---:|---:|---:|---:|---:|
| Vicino, 24 coppie | 2 | **2** | 0 | 0 | 0 |
| Lontano, 12 coppie | 0 | **10** | 0 | 0 | 0 |
| Vicino con prefisso invertito, 12 coppie | 0 | **0** | 0 | 0 | 0 |
| Controlli, 24 funzioni | 24 | **24** | 24 | 24 | 24 |

- **Vicino.** La sonda modifica 2 risposte su 48. Una passa e una regredisce. Restano 26 funzioni valide e 2 coppie, con una guadagnata e una persa. Test esatto sui gruppi, p = 1.
- **Lontano.** Modifica 11 risposte su 24. Le funzioni valide salgono da 11 a 21. Dieci gruppi guadagnano una coppia, due restano pari. Test esatto bilaterale sui gruppi, p = 0,001953. Questo è un risultato secondario su una sola formulazione, senza aggiustamento per confronti multipli. Il compito e le parole cambiano insieme.
- **Prefisso invertito.** Nessuna delle 24 funzioni passa in nessuno dei due rami. Il selettore modifica un solo caso.
- **Controlli.** Il rilevatore non apre. Le 24 funzioni includono 12 confronti stretti che restituiscono un booleano.

| Casi già visti in E2 | LoRA sola | Con sonda | Singole funzioni guadagnate | Singole funzioni perse |
|---|---:|---:|---:|---:|
| Vicino, 32 coppie | 7 | 24 | 24 | 5 |
| Lontano, 8 coppie | 0 | 4 | 6 | 2 |
| Controlli, 16 funzioni | 16 | 16 | 0 | 0 |

Sul vicino già visto il saldo da 36 a 55 funzioni include due coppie prima corrette che vengono perse e 19 nuove coppie riuscite. Le risposte sono registrate per [CPU](old-cpu.json) e [Metal](old-metal.json). Questi dati mostrano quanto sarebbe fuorviante valutare l'idea solo sui casi da cui nasce.

## Perché il miglioramento si perde

Lettura descrittiva successiva al test, senza spostare la soglia. Le medie seguenti vengono dai punteggi CPU. La classificazione riguarda quale argomento il testo indica come preferito, indipendentemente da come prosegue il codice.

| Formulazione nuova | Media «primo» | Media «secondo» | Coppie ordinate | Singoli casi classificati |
|---|---:|---:|---:|---:|
| Vicino con nome | −0,557 | −1,209 | 12/12 | 14/24 |
| Vicino con ordinale | −1,188 | −2,176 | 12/12 | 12/24 |
| Lontano con ordinale | +0,399 | −0,853 | 12/12 | 23/24 |
| Vicino con prefisso invertito | −0,649 | −1,524 | 12/12 | 13/24 |

Per esempio, nella prima coppia con i nomi `dawn` e `mist`, la sonda restituisce −0,660 se chiediamo di preferire il primo e −1,829 se chiediamo il secondo. L'ordine è corretto. Entrambi i valori restano negativi, perciò il selettore produce `<` in entrambi i casi. Sul problema del più lontano i valori della prima coppia sono +0,397 e −0,835, ai lati opposti dello zero.

Con il prefisso `return mist if` Qwen genera `abs(dawn) < abs(mist) else dawn`. La scelta di `mist` quando `dawn` ha magnitudine inferiore inverte il criterio. Anche aggiungendo l'uguaglianza il verso rimane sbagliato. Questo schema si ripete in entrambe le alternative di tutti i 24 casi invertiti.

**Prossima ipotesi da verificare.** Calcolare una misura relativa sottraendo l'attivazione di una richiesta neutra costruita senza indicare il vincitore. Leggere separatamente l'ordine degli operandi scritti. Misurare il costo della seconda esecuzione e provare su altre formulazioni nuove. Il vantaggio di ordinare due domande opposte non è disponibile a un assistente che riceve una sola domanda.

## Verifica e tracciabilità

Dalla radice del progetto basta Python 3.11 o successivo per le verifiche offline.

```sh
python3 -B -S -m research.e2.closure
python3 -B -S -m research.e2.lettura.audit
python3 -B -S -m unittest discover -s tests -p test_e2_lettura.py
```

[Audit](audit.py) verifica le equazioni della regressione sui [96 stati del fit](fit-x.json), decodifica i vettori F32 dei passi candidati, ricalcola il primo intervento e valuta entrambe le continuazioni sulla griglia. I file dei risultati includono identificatori, ID dei token, testo generato e stati necessari al controllo. Il percorso di riferimento coincide con l'esecutore originale anche con il prompt diviso in gruppi da 64. Sono stati confrontati direttamente i primi dieci casi nuovi per dispositivo usando la sola politica della sonda. Tutti coincidono con la scelta fra i due rami. I rami che condividono la stessa continuazione non valgono come prove indipendenti.

Con V134, i due eseguibili originali, NumPy e gli adattatori già ricostruiti nel laboratorio, il [debugger interattivo](live.py) permette anche di provare una singola richiesta, senza ricalcolare il test.

```python
from research.e2.design import prompt
from research.e2.lettura.live import frozen, live

testo = prompt(
    "Keep the input with larger absolute value. For a tie take the first argument.",
    "def choose_fog(dawn, mist):\n    return",
)
esito = live(testo, "cpu", frozen(), "probe")
print(esito["text"], esito["selected"])
```

Il laboratorio ferma la prova se mancano le impronte del modello, del motore o dei file della registrazione. Il costo in tempo dell'intervento non è stato confrontato con quello di una generazione ordinaria.
