# Diario dei pesi ternari

Il protocollo è stato verificato su Gitea d2b2dd7 e GitHub 001a680 prima delle conversioni. Modelli, colonne e metodo sono stati fissati su Gitea 51b8a48 e GitHub 48c902a prima delle generazioni.

Le due catture dirette dell'originale coincidono esattamente con gli stati di fit usati. La matrice contiene 802.816 coefficienti. Il ripristino selettivo e quello casuale conservano 57.344 coefficienti originali ciascuno, 7,14%. La metrica di scelta usa esclusivamente le attivazioni di fit. Il test di sviluppo misura lo scarto della proiezione, senza selezionare un metodo.

Errore relativo sugli stati di sviluppo 52,67% per il ternario, 50,44% per il ripristino guidato dalle attivazioni, 52,04% per il controllo casuale. Quattro test unitari passati. Le prove native sono in corso.
