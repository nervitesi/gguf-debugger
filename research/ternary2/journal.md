# Registro della prova con covarianza

Protocollo e runner pubblicati prima della calibrazione in 8d44f3c su Gitea e d75ea11 su GitHub. Tre test iniziali superati. Sono definite 60 richieste nuove, senza sovrapposizione con E2.

Terminate le 24 catture di calibrazione. Tutte riutilizzabili con verifica di firma e hash. Nessun gradiente o riaddestramento. Scelta delle 64 colonne per metodo conclusa. L’errore locale di calibrazione è 57,54% ternario, 56,43% casuale, 53,42% diagonale, 47,29% covarianza, 49,23% protetto. Nessuna interpretazione semantica di questi errori. Copie di modello e integrità dei byte esterni alla proiezione verificate. Colonne e hash pubblicati prima delle risposte in c646972 su Gitea. In corso i confronti nativi con sei bracci su CPU e Metal.

Correzione della sola data editoriale. Il protocollo riporta per errore 14 dicembre. La pubblicazione e l’esecuzione avvengono il 13 dicembre 2026, come mostrano i commit e le ricevute. Il file congelato viene conservato integralmente.

Conclusione. Tutte le 432 generazioni completate e auditate. Sequenze identiche in 216/216 confronti CPU/Metal. Replay su 1.536 posizioni, nessun vincitore diverso, scarto massimo 0,0153608322. Tracing on/off nullo su 528 righe. I retry dalla cache non avviano inferenze e rifiutano ricevute alterate. Cinque GGUF ricostruiti esattamente, copie temporanee eliminate. Nessun metodo supera il criterio. Il ripristino protetto conserva gli otto controlli originali, gli altri ne perdono uno, nessuno corregge una coppia. Risultati e limiti nel README.
