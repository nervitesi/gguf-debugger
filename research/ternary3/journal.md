# Registro della protezione mediante sensibilità causali

Protocollo e codice pubblicati prima delle catture, Gitea 0f79f02 e GitHub 4680e5e. Tre test iniziali superati. Il nuovo esecutore gguf-causal interviene su ffn_inp-14 e conserva il binario E2. Compilazione configurata esplicitamente con CMake prima delle misure.

Calibrazione conclusa su 40 stati di 24 richieste nuove. Stimate differenze finite su 32 direzioni ortonormali prefissate, 2.560 perturbazioni principali. Tutti i quattro controlli con epsilon dimezzato e tutti i quattro controlli CPU/Metal passano le soglie registrate. Le ricevute e i punteggi sono pubblicati in sensitivity-rows.json. La verifica indipendente ricalcola differenze e giudizi dalle misure. Otto confronti completi con l’esecutore E2 hanno logits identici. Il residuo bersaglio è identificato anche tramite l’uguaglianza con uscita del blocco precedente più proiezione dell’attenzione, errore massimo inferiore a 0,000001.

Colonne e hash dei sette modelli pubblicati prima delle risposte di sviluppo/test, Gitea 24ab944 e GitHub 422e042. La selezione causale resta una stima nel sottospazio di 32 dimensioni. Il ripristino usa i coefficienti originali. Nessun aggiornamento addestrato. Tutti i byte esterni alla singola proiezione sono verificati identici.

In corso 504 risposte libere, con replay separati, su CPU e Metal. Quattro test superati, compreso il rifiuto di punteggi di sensibilità alterati. I risultati parziali non determinano nuove configurazioni.

Conclusione. Terminate 504 risposte libere, 252/252 coppie CPU/Metal identiche. Audit di 2.016 posizioni di replay e 306.302.976 coppie di logits, un vincitore diverso nel diagonale a storia imposta, massimo scarto 0,0180976391. Tracing nullo su 672 righe. Cache riprovata su 28 rapporti senza inferenze, ricevuta alterata rifiutata. Sei ricostruzioni esatte e temporanei rimossi. Nessun criterio superato. Causale 7/8 controlli contro 8/8 dell’originale e della protezione precedente. Nessuna coppia corretta. Report e limiti nel README.
