# Diario E3

Protocollo principale e runner pubblicati prima delle inferenze in 0e8bb40 su Gitea e 7ca9fa8 su GitHub. Tre test iniziali superati. Il modello originale è invariato. Pilota principale 24/48 su CPU e Metal con A in tutte le risposte. Nessuna capacità di confronto attribuibile a questo comportamento. Sviluppo del compito ristretto su Metal 11/20, sotto soglia. Procede il controllo algebrico di quanto sia facile riprodurre un bias e il secondo pilota numerico preregistrato separatamente.

Il secondo pilota numerico termina con 18/24 su entrambi i dispositivi. Anche questa competenza non supera la soglia. Nessun circuito di confronto potrà essere dichiarato validato in E3. Si conclude comunque il controllo di ricostruzione autonoma del comportamento etichettato.

Il primo controllo degli scambi richiedeva uguaglianza esatta fra prefill in batch e ripristino in decode singolo. Ha interrotto le due esecuzioni prima di salvare una ricevuta. I risultati di quelle due chiamate non sono stati conservati. Il nuovo raccoglitore intervene.py salva ogni esito prima di calcolare lo scarto neutro e lo riporta numericamente. Il runner di osservazione originale e le sue catture restano congelati. Queste prove sono esplorative dopo il fallimento dei criteri di competenza, senza promozione del candidato.
