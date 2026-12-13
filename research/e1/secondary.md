# E1 · Piano operativo per le prove secondarie

13 dicembre 2026 · [Protocollo v2](../../experiments/e1-minimal-pairs-protocol-v2.json) · [Esito primario già pubblicato](analysis.json)

La regola decisionale resta quella preregistrata. L'esito `control_regression` è già acquisito. I dettagli che seguono sono fissati dopo l'analisi F64 e prima di arrotondare i pesi o generare risposte libere. Le prove misurano effetti pratici e possibili cause del risultato. Non cambiano il verdetto. Nessun materiale Fresh24 entra nel lavoro.

## 1. Dalle modifiche F64 ai pesi F16

Riprodurre dai dati verificati le quattro soluzioni della stessa equazione lineare. Il modulo registrato conserva le statistiche e non serializza la matrice delle modifiche. Usare le stesse righe, lo stesso ordine, la stessa aritmetica e controllare i risultati contro le statistiche salvate. Ricostruire il placebo di seme 0 dalla soluzione congiunta di ciascuna metà, senza usare gli esiti dell'altra metà. Nessun nuovo criterio di selezione.

| Metà usata per il calcolo | Braccio | Stati | Righe attive | Metà esclusa |
| --- | --- | ---: | ---: | --- |
| A | Obiettivi e controlli | 765 | 25 | B |
| B | Obiettivi e controlli | 755 | 26 | A |
| A | Solo obiettivi | 627 | 21 | B |
| B | Solo obiettivi | 619 | 22 | A |
| A | Placebo 0 | 765 | 25 | B |
| B | Placebo 0 | 755 | 26 | A |

Ogni matrice comprende 277 stati protetti ereditati. L'implementazione V151 gestisce fino a 512 stati e richiede almeno un obiettivo. L'estensione per E1 mantiene la larghezza di 896 e consente al massimo 765 stati. Il placebo deve conservare tutti gli stati sorgente, incluse le posizioni della risposta di riferimento. Per questo caso la maschera è interamente protetta. Le dimensioni maggiori e il trattamento del placebo sono le sole modifiche previste al problema di arrotondamento. Non si dividono o eliminano vincoli per raggiungere la capacità dello strumento.

Usare le celle F16 adiacenti e l'obiettivo binario V151, con un solo calcolo per ciascuna delle 145 righe attive. Il limite è 30 secondi e 2.000 nodi per riga. Sono ammesse soluzioni intere valide entro il limite, senza rivendicare ottimalità globale. Controllare bit e celle, norma massima 10, deriva massima 0,00099 fuori bersaglio, conservazione dei vincitori protetti e margine nominale e previsto sui token bersaglio di almeno 1 dopo l'unione delle righe. Le righe inattive restano immutate. Una riga fallita esclude l'intera esportazione corrispondente. Non ripetere il calcolo e non allentare soglie. Rendicontare anche le righe fallite.

## 2. Esportazione e conferma nativa

Solo le combinazioni braccio/metà che superano i controlli congiunti possono produrre copie GGUF tramite anteprima SHA-256 e scrittore copy-on-write. Verificare contenuto di tutte le righe, identità degli altri byte, impronte, inode e sorgente invariata. Per ogni combinazione esportata controllare le 277 posizioni protette nei 73 contesti originali e i percorsi usati per il calcolo. Rispettare il backend di ciascun contesto protetto. I percorsi E1 usano CPU. Verificare logits con e senza tracing, attivazioni, uguaglianza bit per bit delle coordinate non modificate, vincitori protetti, deriva nativa massima 0,001 e margine effettivo di almeno 1 per i bersagli. Il placebo non deve alterare i vincitori delle posizioni sorgente. Al primo contesto non conforme, documentare i controlli mancanti ed escludere quella copia dalle prove libere.

## 3. Generazione libera e valutazione

Per ciascuno degli 80 prompt ordinari, generare una sola volta su CPU con V134. Per ciascuna copia ammessa generare solo le 40 varianti nella metà esclusa, inclusi i controlli `ceil`. Il massimo registrato è 320 risposte. Usare argmax deterministico, budget di 64 token, quattro thread, contesto 512, tracing disattivato, senza adattatori o ripetizioni. Verificare gli ID e la conclusione delle risposte sui logits originali. Verificare i prefissi comuni con le catture a token imposti e con la base. I confronti sono appaiati per variante sui soli dati disponibili in entrambi i gruppi. Un braccio escluso non viene contato come una risposta errata.

Distinguere coincidenza esatta del riferimento con token di fine, esito degli esempi primari, stress, funzione estratta interamente corretta con fine ed entrambe le funzioni della coppia corrette con fine. Usare esempi e tipi già registrati. Contare come incognite i costrutti esclusi dall'interprete limitato e separare errori sintattici e di esecuzione. Riferire separatamente fallimenti, guadagni, perdite, token e chiamate. Una risposta corretta su esempi finiti non è una dimostrazione per tutti gli interi.

## 4. Diagnosi separata

Il segnale con un esempio nel prompt è emerso nella prova primaria. Un controllo successivo, dichiaratamente esplorativo, usa su V134 le 80 richieste con esempio già fissate per E1. Una sola generazione per richiesta con gli stessi parametri CPU. Pubblicare a parte le misure e confrontare il costo complessivo, incluso il prompt più lungo. Si tratta di nuovi completamenti sugli stessi compiti e di nessuna conferma su dati indipendenti. Nessuna promozione o sostituzione di un braccio.
