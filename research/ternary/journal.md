# Diario dei pesi ternari

Il protocollo è stato verificato su Gitea d2b2dd7 e GitHub 001a680 prima delle conversioni. Modelli, colonne e metodo sono stati fissati su Gitea 51b8a48 e GitHub 48c902a prima delle generazioni.

Le due catture dirette dell'originale coincidono esattamente con gli stati di fit usati. La matrice contiene 802.816 coefficienti. Il ripristino selettivo e quello casuale conservano 57.344 coefficienti originali ciascuno, 7,14%. La metrica di scelta usa esclusivamente le attivazioni di fit. Il test di sviluppo misura lo scarto della proiezione, senza selezionare un metodo.

Errore relativo sugli stati di sviluppo 52,67% per il ternario, 50,44% per il ripristino guidato dalle attivazioni, 52,04% per il controllo casuale. Quattro test unitari passati. Le prove native sono in corso.

## Primo confronto completo Metal

Verificati Gitea b99a048 e GitHub ddb7359. Le quattro copie ricostruite dall'originale e dagli indici pubblicati corrispondono byte per byte ai candidati. Eliminate le copie aggiuntive usate per questo controllo.

Completate 480 richieste Metal. L'originale risolve 1/64 funzioni vicine e 16/16 controlli. La conversione locale conserva 1/64 e 15/16 controlli. Entrambe le ricostruzioni risolvono 0/64 e 15/16 controlli. Nessun braccio completa coppie vicine o lontane. La conversione globale non produce risposte terminate nei 96 casi entro 64 token e perde tutti i controlli. Questi esiti descrivono il benchmark E2, già noto.

Nel campione indipendente di due richieste di sviluppo, per tutti e cinque i modelli su entrambi i dispositivi, le 280 righe confrontate con e senza callback coincidono sui logits e sui vincitori. La CPU sta completando le stesse richieste.

## Verifiche di riproducibilità

Verificati Gitea 8a3ac12 e GitHub 85783ab. Ripristinare tutte le colonne della proiezione ternaria produce nuovamente l'esatto SHA-256 del GGUF originale. L'[ambiente](environment.json) conserva le impronte dei due binari, del fit e delle due basi.

Sui primi tre bracci CPU completati, i conteggi delle funzioni coincidono con Metal. Il ternario locale supera 2.609 ingressi vicini su CPU e 2.615 su Metal, con una sequenza libera diversa. L'originale ha la differenza di sequenza già osservata in E2. La ricostruzione selettiva coincide sui token fra dispositivi.

## Chiusura del confronto

Confermati Gitea 2f04619 e GitHub d465d16. Completate tutte le 960 generazioni. Nessuna promozione. La conversione globale perde tutti i controlli su entrambi i dispositivi e non termina entro 64 token. I risultati della selezione dalle attivazioni coincidono fra dispositivi ma non recuperano funzioni complete. Il casuale perde anche test-guard-08 sulla CPU, generando testo extra.

Riletti 433.017.600 valori dei logits su 2.850 posizioni forzate. Nessun cambio di vincitore CPU/Metal. Scarto massimo assoluto 0,0283231735. In generazione libera coincidono 477 sequenze su 480 coppie di esecuzioni. Le differenze riguardano originale, ternario locale e casuale, una per braccio. Le sequenze dell'originale riproducono esattamente quelle E2 sul proprio dispositivo.

Sei test specifici superati. L'audit funziona con Python 3.12 e 3.14 senza pacchetti esterni. SHA-256 della ricevuta eb15c1c352ef77266ef729bf3b6267d78fba9103613294196f535390cca04a7d. Conservati candidati e file grezzi per controlli futuri. Le copie duplicate della verifica di esportazione e della ricostruzione completa sono state rimosse automaticamente.
