# Diario E3c

Protocollo, esecutore separato e codice pubblicati prima delle catture, Gitea 3d854f7 e GitHub 9bfca31. Due test iniziali superati. Prime 12 lettere note come scoperta, dati precedentemente osservati. Tracing indipendente delle 336 teste, confronti on/off con logits identici su CPU e Metal.

Ranking pubblicato prima degli interventi in 2ac4414 e 54c3975. La testa 16/7 assegna massa media 0,82174 al simbolo. Le otto teste migliori sono nei blocchi 15..18, contando da zero. Sviluppo con sette lettere note, donatori ciclici, scambi confinati alle 64 coordinate di ciascuna testa, azzeramenti e rumore di pari norma. Nessuno degli undici gruppi trasferisce la risposta al donatore. La regola prefissata seleziona per parità il gruppo singolo 16/7. Il criterio di sufficienza sullo sviluppo fallisce. Si osservano comunque variazioni nei margini, da riportare separatamente. La conferma è avviata senza cambiare selezione o soglie.

Selezione pubblicata prima della conferma in d92316a su Gitea e 2c5539e su GitHub. Conferma con 12 prompt nuovi e cifra irrilevante, Qwen 12/12 su entrambi i dispositivi. Testa 16/7 sempre massima sulla lettera, massa media 69,47%. Trasferimento al donatore solo 1/12 contro 0/12 del rumore, sotto soglia. Azzeramento conserva il primo token 12/12. Effetto netto sul margine circa +1,857. Nessuna promozione.

Controlli nativi addizionali sui vecchi M e N in ciascun backend verificano baseline identica rispetto al binario E3 precedente, self-swap a norma nulla e vincitore conservato. L’analisi retrospettiva delle ricevute E3b mostra trasferimenti 7/7 dal residuo dei blocchi 20..23, senza modificare la selezione di conferma. I limiti della storia KV mantenuta sono espliciti nel rapporto. Nessun nuovo modello autonomo.

La cache viene riletta su dieci rapporti con chiamate native e tracer disabilitati. Intestazione alterata rifiutata. Quattro test e audit portabile completati. Fase conclusa con sede di attenzione identificata e criterio di sufficienza respinto.
