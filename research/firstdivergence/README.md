# Dove la generazione libera si allontana dalla soluzione corretta

La diagnosi distingue tre punti di intervento. Su 16 risposte non corrette, cinque divergono dalla soluzione di riferimento già al primo token, cinque al confronto inclusivo/stretto e sei alla fine del codice, continuando invece di emettere EOS. Gli otto controlli aritmetici passano. CPU e Metal producono le stesse sequenze e gli stessi punti di scarto su tutte le 24 richieste.

Il [protocollo](protocol.md) e il codice sono stati pubblicati prima delle risposte in 697dba6 su Gitea e 5496db6 su GitHub. Questa fase è diagnostica, senza riaddestramento, modifiche ai pesi o interventi sulle attivazioni. Il Qwen originale conserva SHA-256 e068c194d738e7a137fdc3f36f9352b67c24fde3d1f07f62fa408f5958bbae3a.

## Misura e risultati

Ventiquattro richieste nuove, con quattro gruppi di nomi, otto funzioni sul numero più vicino a zero, otto sul più lontano e otto controlli aritmetici. La specifica richiama esplicitamente valori assoluti e conservazione del segno. Cambia la formulazione rispetto alle prove precedenti. Questi punteggi non misurano il progresso di un modello rispetto ai prompt vecchi. La coorte è piccola e scritta a mano.

Il modello genera liberamente per massimo 64 token. Un replay separato segue una soluzione di riferimento e include la predizione di EOS. Il prefisso comune deve riprodurre tutti i vincitori della generazione libera, compreso il primo token diverso. L’interprete limitato di E2 controlla formato, fine della risposta e 169 ingressi. I programmi equivalenti restano corretti anche se diversi dal riferimento. Un test specifico verifica questa distinzione. Nei risultati reali nessuna soluzione alternativa supera l’intero criterio.

| Risultato per backend | Numero |
|---|---:|
| Funzioni vicine corrette | 0/8 |
| Funzioni lontane corrette | 0/8 |
| Coppie di regole opposte corrette | 0/8 |
| Controlli aritmetici corretti | 8/8 |
| Risposte non corrette con primo scarto iniziale | 5 |
| Risposte non corrette con primo scarto all’operatore | 5 |
| Risposte non corrette con primo scarto a EOS | 6 |

Le categorie classificano soltanto il primo scarto. Una risposta può contenere anche errori successivi. Lo scarto dal programma canonico non identifica automaticamente la causa dell’errore semantico.

I cinque scarti iniziali scelgono min o max al posto dell’argomento necessario alla soluzione di riferimento. Quelli all’operatore scelgono il confronto stretto dove il riferimento richiede quello inclusivo. Nei sei scarti a EOS il modello ha già scritto l’intera soluzione corretta, poi aggiunge due ritorni a capo e prosegue con testo estraneo. In questi sei casi la perdita è attribuibile alla prosecuzione dopo il codice richiesto.

Interrompere esattamente quei sei casi nel punto individuato conserverebbe il programma di riferimento, già verificato sui 169 ingressi. È uno scenario controfattuale che usa il riferimento. Nessun rilevatore autonomo di arresto è stato realizzato o testato in questa fase. La sola correzione dell’arresto non risolverebbe nessuna coppia intera di questa coorte, perché l’altro lato delle coppie rimane errato.

Il residuo ffn_inp-14 è stato catturato al primo scarto, comprese le cinque posizioni immediatamente successive al prompt. Quei vettori sono disponibili nelle righe dei rapporti cpu.json e metal.json. Fino a quel punto la storia coincide con quella realmente generata. Gli stati successivi sulla risposta imposta descrivono una storia controfattuale. La cattura passiva deve riprodurre tutti i vincitori del replay di riferimento.

Confrontate 491 posizioni e 74.600.576 coppie di logits sull’intera risposta di riferimento, compresa la predizione finale. Massimo scarto assoluto CPU/Metal 0,02009511, nessun vincitore diverso. Le 24 generazioni libere e i 24 primi scarti coincidono. I file grezzi restano locali e vincolati dagli hash. L’audit pubblico ricalcola punteggi, prefissi, token, primi scarti e classificazioni. La prima riduzione dei dati è conservata in audit-initial.json, prima dell’aggiunta esplicita delle tre categorie in audit.json.

La ripresa da cache è stata provata con chiamate native disabilitate. Zero nuove inferenze, rapporti invariati e intestazione alterata rifiutata. Quattro test specifici controllano punti di scarto, soluzioni equivalenti, risposte attese e rifiuto di una posizione alterata.

## Che cosa cambia nella direzione di ricerca

Il prossimo confronto dovrebbe misurare separatamente un rilevatore di arresto che usi soltanto il testo generato, una correzione della preferenza fra operatori e un intervento sulla costruzione iniziale dell’espressione. Prima di correggere i pesi occorre verificare causalmente quale spostamento nello stato cambia il seguito della generazione, mantenendo gli otto controlli corretti. Un obiettivo di conservazione dell’originale lascia intatti anche gli errori originali. Questa diagnosi fornisce i punti da esaminare, senza dimostrare ancora una correzione autonoma o generalizzabile.

I prompt di questa fase sono ormai osservati. Qualsiasi nuova conferma richiede richieste nuove e un protocollo fissato prima delle risposte. Questa fase è conclusa.

## Verifica

Dalla radice del progetto, con Python 3.11 o successivo e la libreria standard.

```sh
python3 -B -S -m research.firstdivergence.verify
```

Per riaprire tutti i logits dei file grezzi locali servono NumPy e traces/firstdivergence.

```sh
python3 -m research.firstdivergence.audit --raw
```
