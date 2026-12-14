# Diario

Il 14 dicembre 2026 il protocollo, il motore, i test iniziali e le 24 richieste nuove sono stati pubblicati in 6584c7e su Gitea e 74480a7 su GitHub prima delle generazioni.

Sui casi noti la base riproduce le sequenze precedenti su entrambi i dispositivi. Con il solo arresto si passa da 8 a 14 risposte corrette e da 1.003 a 573 predizioni. Il motore arresta 11 volte la generazione al confine di riga. I sei recuperi e le altre regole verranno verificati individualmente nell’audit.

Dopo il checkpoint 081c353 su Gitea e 8ef241c su GitHub sono terminate tutte le 480 generazioni. Su nomi nuovi l’arresto guadagna tre funzioni, la combinazione risolve sei coppie con tutti e otto i controlli invariati. In una funzione già errata si perdono 120 ingressi corretti. Il rapporto descrive il limite. Le 240 repliche coincidono. La verifica della cache ha riletto i 20 rapporti con inferenza disabilitata e rifiutato un’intestazione alterata.
