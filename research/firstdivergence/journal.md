# Registro della diagnosi

Protocollo e codice pubblicati prima della raccolta, Gitea 697dba6, GitHub 5496db6. Tre test iniziali superati. Ventiquattro nuove richieste diagnostiche, senza modifiche al modello.

Completate 48 generazioni libere, 48 replay dell’intera risposta di riferimento e 48 catture passive del residuo. Sequenze ed esiti CPU/Metal identici. Otto controlli su otto corretti e nessuna coppia corretta. Sedici risposte falliscono il criterio completo. Primo scarto iniziale in cinque, all’operatore in cinque e a EOS in sei. I sei casi a EOS hanno già completato il codice di riferimento corretto. Queste categorie classificano il primo scarto e non identificano ogni errore successivo.

Audit grezzo su 491 posizioni e 74.600.576 coppie di logits, nessun vincitore diverso e scarto massimo 0,0200951099. Audit iniziale conservato quando sono state aggiunte le categorie dai token pubblicati. Retry con inferenza disabilitata completati, intestazione alterata rifiutata. Dati, limiti e direzione successiva nel README.
