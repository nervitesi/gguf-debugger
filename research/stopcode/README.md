# Arresto dopo una singola espressione Python

Il motore sperimentale usa Qwen2.5-Coder 0,5B F16 originale. A ogni predizione il processo nativo invia il token proposto al decoder Python. Quando il token introduce una nuova riga, il decoder verifica con il parser di Python se il testo precedente forma un’espressione completa. In quel caso restituisce il testo fino al confine e chiude la generazione. Se la riga fa parte di un’espressione incompleta continua a generare. Il controllo usa solo il testo prodotto. Può fermare anche un’espressione sbagliata. Non esegue il codice.

Due regole facoltative leggono una specifica inglese esplicita sul confronto di valori assoluti. La prima sostituisce il token iniziale min o max con il primo token del nome del primo argomento. La seconda legge dal prompt quale argomento ha precedenza e quale distanza scegliere. Interviene se il modello propone un confronto dopo la forma riconosciuta, per esempio `x if abs(x)`. Il motore inserisce il token scelto nella sequenza e Qwen genera il seguito. Le regole incorporano conoscenza del compito. Il risultato riguarda il sistema con decoder esterno. Il GGUF resta invariato, senza addestramento.

## Uso locale

Con il progetto configurato per llama.cpp, NumPy e l’originale indicato nel [protocollo](protocol.md), compilare il nuovo esecutore. Si può impostare E2_ORIGINAL per indicare la posizione del modello. La modalità predefinita della nuova CLI usa il solo arresto.

```sh
cmake -S . -B build
cmake --build build --target gguf-stopcode
python3 -m research.stopcode.complete 'Return the sum of x and y.' 'def add(x, y):' --backend metal
python3 -m research.stopcode.complete 'Compare abs(x) and abs(y). Return the input with the smaller absolute value, preserving that input’s sign. Equal absolute values favor x.' 'def closest(x, y):' --backend cpu --arm both --trace
```

Le modalità sono base, stop, operator, initial e both. Le ultime tre includono l’arresto. Con --trace si vedono testo, motivo di arresto, vincitore naturale top, relativo punteggio max, decisione del decoder ed eventuale sostituzione. I campi ereditati le e lt in questo esecutore non sono configurati per misurare gli operatori e vanno ignorati. Per le sostituzioni il campo score riporta il logit del token inserito. La modalità esterna è pensata per una sola espressione di return. Non è adatta alla generazione generica di programmi multilinea.

## Metodo

Due gruppi da 24 richieste, con 8 controlli aritmetici e 8 coppie di regole opposte per gruppo. I primi casi provengono dalla [diagnosi del primo scarto](../firstdivergence/README.md). La conferma usa nomi nuovi con la stessa formulazione esplicita. Per ogni funzione si richiedono un’espressione ammessa, conclusione entro 64 predizioni e 169 ingressi corretti compreso il tipo. L’arresto esterno conclude l’uscita del sistema. Il conteggio eog riguarda solo la fine emessa spontaneamente dal modello. Le due repliche tecniche non aumentano la numerosità del campione.

La verifica offline usa Python 3.11 o successivo e la libreria standard.

```sh
python3 -B -S -m research.stopcode.audit
```

L’audit rilegge le decisioni, ricompone i testi, confronta i prefissi comuni con la base e ricalcola i punteggi e i cambiamenti per ingresso. I rapporti nativi conservano la sequenza di ogni intervento. Il [diario](journal.md) riporta i passaggi pubblicati.

## Risultati

480 generazioni native. Tutti i 240 confronti CPU/Metal coincidono su token proposti, sostituzioni, testo e motivo di arresto. Le otto risposte di controllo in ciascun gruppo restano identiche alla base per ogni modalità e backend, compresi i punteggi registrati. La base riproduce le sequenze della diagnosi precedente. I conteggi per dispositivo comprendono gli otto controlli.

| Modalità | Note /24 | Coppie note /8 | Nuove /24 | Coppie nuove /8 | Arresti esterni nuovi | Predizioni nuove |
|---|---:|---:|---:|---:|---:|---:|
| Base | 8 | 0 | 8 | 0 | 0 | 832 |
| Arresto | 14 | 0 | 11 | 0 | 5 | 628 |
| Arresto e operatore | 19 | 5 | 13 | 2 | 5 | 628 |
| Arresto e inizio | 15 | 0 | 14 | 0 | 15 | 468 |
| Tutte le regole | 23 | 7 | 22 | 6 | 15 | 468 |

Il solo arresto recupera i sei casi noti con espressione già corretta e tre sui nomi nuovi. Nei casi noti le predizioni passano da 1.003 a 573. Sui nomi nuovi il calo è del 24,5%. Il conteggio include la predizione che segnala la nuova riga. Non abbiamo misurato la latenza, che include anche la comunicazione con Python.

Le regole superano i criteri fissati sulle funzioni e sulle coppie. Nessuna funzione interamente corretta viene persa. Nei nuovi casi la combinazione modifica 18 token e risolve tre coppie vicine e tre lontane. Le due funzioni ancora errate sono test-marzipan-near-1, che restituisce la magnitudine perdendo il segno, e test-saffron-far-1, che inverte gli argomenti restituiti.

**Regressione sui singoli ingressi.** Rispetto al solo arresto, sui 24 casi nuovi confrontabili la combinazione guadagna 924 ingressi e ne perde 120. Le perdite sono tutte nella seconda funzione citata, che scende da 133 a 13 ingressi corretti su 169. Con i nomi noti si osserva lo stesso problema su test-heliodor-far-1. Il solo arresto e la variante con operatore conservano ogni ingresso già corretto nei confronti disponibili con la base. I confronti con la base escludono le risposte prive di espressione valutabile, perciò coprono 19 funzioni nuove e 13 note. Vedi [audit](audit.json).

Per questa ragione la CLI usa il solo arresto come impostazione iniziale. I risultati con le regole specifiche dimostrano un effetto del controllo esterno sotto la stessa formulazione. Non dimostrano una nuova capacità nei pesi del modello. Una verifica successiva dovrebbe cambiare le formulazioni e misurare la conservazione dei singoli ingressi quando si interviene sul primo token.
