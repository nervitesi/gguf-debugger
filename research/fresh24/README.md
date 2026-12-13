# Fresh24 · Il miglioramento sui prompt sorgente non si trasferisce

13 dicembre 2026 · [Piano prima della prova](plan.json) · [Risposte](outcomes.json) · [Prime divergenze](forks.json) · [Diario](../2026-12-13-e1-fresh24.md)

**V151 perde esempi e richiede più lavoro di entrambi i controlli su CPU e Metal.** L'audit delle 96 esecuzioni è superato. I criteri di qualità e di efficienza falliscono su entrambi i backend. V151 rimane sperimentale.

## Risultati ufficiali

| Backend | Modello | Primari su 128 | Stress su 32 | Corretti su 160 | Errati | Senza verdetto | Limite di 64 token raggiunto senza fine |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | V134 | 65 | 10 | **75** | 65 | 20 | 8/16 |
| CPU | V142 | 62 | 10 | **72** | 68 | 20 | 8/16 |
| CPU | V151 | 59 | 10 | **69** | 71 | 20 | 9/16 |
| Metal | V134 | 63 | 10 | **73** | 67 | 20 | 7/16 |
| Metal | V142 | 60 | 10 | **70** | 70 | 20 | 7/16 |
| Metal | V151 | 57 | 10 | **67** | 73 | 20 | 8/16 |

Gli esempi verificano 16 funzioni o completamenti. Più esempi esercitano la stessa risposta e diverse richieste condividono la regola matematica. Non si possono trattare 960 valutazioni come 960 richieste indipendenti. Anche CPU e Metal ricevono le stesse domande.

- **12 espressioni da scrivere per intero.** Per ciascuna combinazione modello/backend il valutatore ufficiale certifica 0/12 con tutti i dieci esempi corretti e con un token di fine (EOG). Il limite del valutatore sul quadrato è discusso sotto.
- **2 richieste di arresto.** Tutti risolvono i venti esempi con il prefisso fornito. Solo una risposta su due si ferma subito. L'altra aggiunge `if divisor else dividend` a un'espressione già completa.
- **2 richieste di continuazione.** Tutti si fermano immediatamente in entrambi i casi. Nessuno completa il raddoppio o la negazione richiesti. I valori che coincidono su singoli esempi non dimostrano l'esecuzione dell'operazione.

Per superare il criterio di qualità serviva, su ogni backend e contro **ciascuno** dei controlli, almeno una nuova funzione completa con EOG e un errore precedente noto. Non erano ammesse regressioni, nuove incognite, perdite di funzioni già complete o di successi sui prefissi forniti. V151 non guadagna alcun esempio, non introduce nuove incognite e perde sei esempi rispetto a V134, tre rispetto a V142. Tutte le perdite sono sui casi primari.

## Dove cambia la risposta

| Richiesta | V134 | V142 | V151 | Casi persi da V151 rispetto a V134 |
| --- | ---: | ---: | ---: | --- |
| `f24_upper_quotient` | 9/10 | 9/10 | 8/10 | `(0, -9)` |
| `f24_upper_double` | 3/10 | 0/10 | 0/10 | `(0, -9)`, `(1, -9)`, `(-1, 9)` |
| `f24_count_odd_signed` | 5/10 | 5/10 | 3/10 | `(2, 3, 4)`, `(-2, -3, -4)` |

Questi risultati sono uguali su CPU e Metal. V151 scrive `(dividend + divisor) // divisor`, che restituisce 1 al posto di 0 quando il dividendo è zero. Per contare i dispari scrive `(first < 0) + (second < 0) + (third < 0)`. Conta i segni negativi e restituisce 0 e 3 invece di 1 e 1. Sul doppio V142 e V151 emettono entrambi `int(value / unit) + 1`.

**Primo token diverso tra V142 e V151 sui due prompt con perdite.** In entrambi i casi vince la riga 320, una parentesi aperta preceduta da uno spazio. Le celle mostrano il logit del token scelto da V142 meno quello del token 320, a identico input. Un cambio da positivo a negativo inverte la scelta.

| Prompt | Token di V142 | CPU V142 → V151 | Metal V142 → V151 |
| --- | --- | ---: | ---: |
| Quoziente arrotondato in alto | `45880`, spazio e `dividend` | +0,36801 → −0,17939 | +0,37425 → −0,17218 |
| Conteggio dei dispari | `220`, spazio | +0,32944 → −0,18684 | +0,33067 → −0,18554 |

La riga vincente dipende dal controllo. Rispetto a **V134**, sul conteggio dei dispari il primo cambio arriva al terzo token, da ` +` a ` <` (riga 366). Sul doppio si manifesta al quinto token, da una parentesi con a capo a una senza (riga 8). Queste osservazioni localizzano la prima scelta differente. Non dimostrano che una sola riga spieghi l'intera risposta o che modificarla risolva il problema.

## CPU e Metal

Le sequenze coincidono in **45/48** confronti. In tutti e tre i modelli il solo disaccordo è `f24_strict_opposition`. Al decimo token, dopo `first < 0 and second < 0`, il margine fra la riga 271 (due a capo) e la 476 (` or`) è **+0,001395** su CPU e **−0,001441** su Metal. Entrambe le righe sono fuori dall'insieme modificato.

La CPU prosegue con testo accessorio fino a 64 token e supera 5/10 esempi. Metal aggiunge `or first > 0 and second > 0`, si ferma a 20 token e supera 3/10. Nessuna delle due espressioni verifica che i segni siano opposti. Questo singolo prompt spiega la differenza di due esempi e di 44 token tra i backend in ogni modello. Il margine mostra quanto la scelta sia vicina a un pareggio. La registrazione non isola l'operazione interna responsabile dello scarto.

## Costo effettivo

| Backend | Modello | Token generati, EOG incluso | Token elaborati, prompt incluso | Chiamate di decodifica |
| --- | --- | ---: | ---: | ---: |
| CPU | V134 | 585 | 1.890 | 600 |
| CPU | V142 | 609 | 1.914 | 624 |
| CPU | V151 | 653 | 1.958 | 668 |
| Metal | V134 | 541 | 1.846 | 556 |
| Metal | V142 | 565 | 1.870 | 580 |
| Metal | V151 | 609 | 1.914 | 624 |

Ogni richiesta con `p` token di prompt e `n` token generati richiede `p + n − 1` token elaborati e `ceil(p / 64) + n − 1` chiamate. Il primo token viene scelto alla fine del prefill. Per superare la soglia servivano la qualità richiesta, nessun aumento dei due costi rispetto a entrambi i controlli e almeno una riduzione stretta per backend. V151 aumenta entrambi i costi di 68 rispetto a V134 e di 44 rispetto a V142 su ciascun backend. Questi contatori non misurano latenza o energia.

## Diagnosi successiva con potenze limitate

Il valutatore fissato prima della prova esclude l'operatore `**`. Di conseguenza lascia 16 esempi primari e 4 di stress senza verdetto in ogni cella. Un controllo separato riconosce le sole forme osservate `integer ** 2` e `10 ** scale` con `abs(scale) <= 19`. Verifica sia il valore sia il tipo, anche sugli interi grandi.

| Esempi esclusi in ciascun backend | V134 | V142 | V151 |
| --- | ---: | ---: | ---: |
| Quadrato | 10/10 | 10/10 | 10/10 |
| Quoziente esatto con troncamento | 2/10 | 2/10 | 0/10 |

Tutti e tre scrivono bene il quadrato e terminano. Per il quoziente interpretano `scale` come un esponente decimale. Anche includendo questi esempi la conclusione resta negativa. Il controllo è posteriore alla raccolta e rimane separato dai punteggi ufficiali.

## Disegno, dati e riproduzione

I tre GGUF F16 derivano da Qwen2.5-Coder-0.5B-Instruct. V134 è la base del confronto. V142 e V151 sono due varianti di V134. Sono stati usati i file già esistenti, con pesi fissi, senza nuovi adattamenti, loop, replay o secondo tentativo. I controlli sui 277 stati protetti, sulle 116 predizioni di riferimento e sulle 65 risposte sorgente erano già superati.

Il [piano](plan.json) contiene le impronte del protocollo, dei modelli, del codice e dei [16 compiti originali](tasks.json). Le ricevute di [V134](base-checkpoint.json), [V142](incumbent-checkpoint.json) e [V151](candidate-checkpoint.json) registrano la fase di raccolta precedente all'audit. Tutte le 48 esecuzioni Metal documentano il trasferimento di 25/25 strati alla GPU. Il confronto greedy comprende 3.562 passi e 151.936 logits per passo. Su 1.452 passi con input comune, fra V151 e i controlli sullo stesso backend ogni coordinata fuori dalle 12 righe modificate coincide bit per bit. Dopo la prima divergenza non si confrontano più logits con storie differenti.

Dalla radice del progetto, con Python 3.10 o successivo e la sola libreria standard, si possono ricalcolare i valori attesi, gli esiti, i costi e le soglie. Il controllo usa le espressioni della prima riga, senza eseguire il codice generato. Verifica le impronte pubblicate e la coerenza delle prime differenze con gli ID dei token.

```sh
python3 -I -B research/fresh24/verify.py
python3 -B -m unittest discover -s tests -p 'test_fresh24_public.py'
```

Il controllo diretto degli argmax richiede NumPy e i 288 file grezzi del laboratorio. Rilegge le impronte e i buffer e confronta i risultati con [forks.json](forks.json). Nessuno di questi comandi genera nuove risposte.

```sh
python3 -B research/fresh24/inspect_logits.py traces/multiprompt-fresh24/research-v157
python3 -B -m unittest discover -s tests -p 'test_fresh24_logits.py'
```

L'audit integrale su Gitea è in `experiments/multiprompt-fresh24-v157-audit.json`. La [copia portabile](outcomes.json) omette i percorsi locali e aggiunge gli ID dei token, le righe modificate e le impronte dell'audit e del protocollo. Le impronte consentono confronti con le copie registrate. La sola copia pubblica non consente di ricostruire gli interi vettori di logits.

## Decisione per la ricerca

Fresh24 è chiuso e resta escluso da adattamenti, selezione di configurazioni e nuove conferme. Il successo sui dati sorgente non basta a dimostrare il trasferimento della regola. Il [protocollo E1 corretto](../e1-v2.md) usa varianti già fissate, controlli appaiati e un confronto con il placebo. Anche la [raccolta indipendente E1](../e1/README.md) è ora conclusa. I risultati di Fresh24 non sono entrati nel calcolo E1.
