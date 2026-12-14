# Primo scarto in generazione libera

14 dicembre 2026. Diagnosi sull’originale Qwen2.5-Coder 0,5B F16, senza riaddestramento né modifica dei pesi. Lo scopo è localizzare il primo scarto da una soluzione di riferimento e verificare se precede il bivio studiato. La correttezza semantica viene valutata separatamente, perché programmi diversi possono essere equivalenti.

Ventiquattro nuove richieste diagnostiche fissate prima delle risposte, quattro gruppi di nomi, otto funzioni vicine, otto lontane e otto controlli aritmetici. La specifica richiama esplicitamente il confronto delle grandezze assolute e la conservazione del segno dell’input. Questi prompt non sono un confronto diretto con i punteggi dei prompt precedenti. Nessuna stima generale delle capacità. Ogni funzione richiede il formato E2, fine risposta entro 64 token e 169 ingressi corretti. CPU e Metal sono repliche tecniche.

Generare liberamente con l’esecutore E2 congelato. A parte imporre l’intera risposta di riferimento fino alla predizione di EOS e conservare tutti i logits. Verificare che ogni vincitore sul prefisso comune coincida con la generazione libera, fino al primo scarto. Riportare la posizione del primo scarto, token generato e atteso, margine, lunghezza del prefisso comune, correttezza e formato della risposta. Una soluzione diversa ma semanticamente corretta resta un successo.

Con l’esecutore gguf-causal già verificato catturare il residuo ffn_inp-14 sulla stessa storia. Salvare lo stato al primo scarto, anche se coincide con il primo passo dopo il prompt. Il vettore del primo scarto coincide con la storia reale soltanto fino a quella posizione. Gli stati successivi sulla risposta imposta sono controfattuali. Verificare i vincitori delle catture contro il replay E2. Nessun intervento né selezione di pesi in questa fase.

Confrontare CPU/Metal su testo, esiti, primo scarto e logits di ogni passo. Conservare file, hash, ricevute e retry. Pubblicare risultati e audit sui due server. I risultati serviranno per preregistrare una futura correzione sul percorso realmente generato, con controlli di conservazione. Questa fase non produce un modello corretto.
