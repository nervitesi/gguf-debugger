# Due analisi esplorative aggiunte dopo la selezione del blocco

Queste analisi sono state definite prima di aprire il test, quando era già noto il blocco 14. Non cambiano il sito, la classifica o i metodi registrati.

## Risalire all'adattatore

Per la LoRA addestrata scelta sullo sviluppo, eseguire V134 nativo con e senza adattatore su tutte le 112 richieste di fit, imponendo gli stessi token. Estrarre l'ingresso X della proiezione e la differenza D nel residuo subito dopo la proiezione, prima della FFN. Fino a quel punto la rete è congelata e i due ingressi devono coincidere. Utilizzare solo X e D per stimare il prodotto dei due fattori. Risolvere ai minimi quadrati con soglia relativa 1e-6 e ridurre a rango 2 mediante SVD della risposta proiettata sullo spazio osservabile. Confrontare **dopo** la stima con il prodotto dell'adattatore noto. Riportare rango e condizionamento di X, errore sui vettori e sui pesi, accordo su logits e risposte libere delle 40 richieste di sviluppo, che non partecipano alla stima. I casi di sviluppo sono già stati usati per decidere il checkpoint.

Usare separatamente il fattore B negato della LoRA nota insieme all'originale e verificare il ritorno alla base, incluse le differenze di arrotondamento. Campione di tracciamento completo su CPU e Metal con le due prime richieste di sviluppo e riferimento completo fino all'ultima previsione. I due fattori possono cambiare base nello spazio di rango due lasciando invariato il prodotto. Si interviene su uno strato con ingressi e uscite misurabili, non si inferiscono pesi arbitrari dal testo finale.

## Teste e percorso

Scomporre l'ingresso della proiezione del blocco selezionato nelle 14 teste di 64 coordinate. Sulla ricostruzione differenziabile di V134 valutare prima lo scambio di tutte le teste a confronto con lo scambio nativo. Quindi sostituire solo una testa per volta all'ultimo passo comune, mantenendo il resto del contesto del ricevente. Individuare su sviluppo la testa con effetto medio più positivo e rileggere la stessa testa sul test. Conservare il segno e la distribuzione, anche se la testa migliore cambia. La non linearità dei blocchi successivi impedisce di sommare le attribuzioni come fossero indipendenti.

La vista del percorso mostrerà i risultati reali per strato, i due versi dello scambio, i controlli casuali e l'esito della generazione. Le posizioni disegnate sono una convenzione grafica. Una testa con effetto negativo sul prefisso imposto non va cancellata per questo motivo.
