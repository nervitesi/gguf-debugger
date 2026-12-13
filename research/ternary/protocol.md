# Ternarizzazione senza riaddestramento

13 dicembre 2026. Prima prova sul Qwen originale e confronto descrittivo sui 96 problemi E2 già pubblici. Questi dati non sono un nuovo test indipendente. Nessuna selezione di candidati sugli esiti.

Base Qwen2.5-Coder 0,5B F16 originale, SHA-256 e068c194d738e7a137fdc3f36f9352b67c24fde3d1f07f62fa408f5958bbae3a. V134 compare come riferimento storico nei rapporti E2. I nuovi candidati derivano tutti dall'originale.

Per ogni riga W della matrice calcolare s = media(|W|). T = s × clip(round(W/s), −1, 1). Scrivere i valori dequantizzati nel tipo GGUF preesistente. Tre simboli e una scala per riga. Non si presume una riduzione del file né un'accelerazione del motore.

Cinque bracci fissati. Originale, sola proiezione blk.14.attn_output.weight ternaria, stessa proiezione con 64 colonne originali ripristinate, stessa quantità di colonne scelte casualmente con seme 217031, tutte le matrici bidimensionali dei 24 blocchi ternarie. Embedding, uscita, bias e normalizzazioni rimangono esclusi dalla conversione globale.

Ricostruzione selettiva senza gradienti. Per ogni colonna calcolare energia media delle sue attivazioni X sui 1.403 stati di risposta del fit E2, moltiplicata per la somma dei quadrati dell'errore dei pesi di quella colonna. Ripristinare le 64 con punteggio maggiore, parità a favore dell'indice minore. È un'approssimazione diagonale che trascura le correlazioni fra colonne. Pubblicare anche l'errore completo ||X(T−W)ᵀ||, sul fit e sui 64 stati di sviluppo tenuti da parte. Le attivazioni vengono da V134, che ha gli stessi pesi dell'originale prima del blocco 23. Verificare su due richieste il loro accordo con una cattura diretta dell'originale.

Generazioni native greedy su CPU e Metal con gguf-e2 e cache svuotata fra richieste. Stessa griglia di 169 ingressi e criterio E2. Salvare testo, token e logits completi dei prefissi imposti, confrontandoli passo per passo fra dispositivi. Separare funzioni, coppie vicine, coppie lontane e controlli. Riportare tutti i candidati, inclusi fallimenti. Nessun aggiornamento addestrato, nessuna promozione automatica.

[BitNet b1.58](https://arxiv.org/abs/2402.17764) descrive una ricetta di addestramento ternaria. Questa conversione posteriore non ne implica le prestazioni.
