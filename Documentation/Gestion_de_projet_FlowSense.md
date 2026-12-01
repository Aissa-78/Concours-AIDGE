# Gestion de projet FlowSense

Challenge AIDGE 2026 · ENSEA · Mise à jour du 1er décembre 2026

**El Gaamouch Aïssa · Mebarki Ilian · El Baroud Elias**

## Diagramme de Gantt

Les dates des tâches à venir sont prévisionnelles. Les jalons du cours et du Challenge figurent dans le planning.

```mermaid
%%{init: {"theme":"base","themeVariables":{"taskBkgColor":"#B66B8D","taskBorderColor":"#681938","doneTaskBkgColor":"#A31950","doneTaskBorderColor":"#681938","taskTextDarkColor":"#26131D","taskTextLightColor":"#FFFFFF","sectionBkgColor":"#FBF5F8","sectionBkgColor2":"#F2E3EB"}}}%%
gantt
    dateFormat YYYY-MM-DD
    axisFormat %d/%m
    todayMarker off
    section Travaux réalisés
    Cadrage et besoins :done, a, 2026-10-01, 9d
    Données, entraînement et tests PC :done, b, 2026-10-12, 46d
    Caméra et prototype de comptage :done, c, 2026-11-17, 14d
    Export INT8 et validation sur Colibry :done, d, 2026-12-01, 1d
    section Essais et optimisation
    Mesure électrique au shunt :e, 2026-12-02, 6d
    Essais de comptage sur passages réels :f, 2026-12-02, 8d
    Ajuster mouvement, cadence et veille :g, 2026-12-10, 8d
    section Cours de management
    Préparer les slides et le rapport de cours :h, 2026-12-02, 13d
    Présentation de management :milestone, j1, 2026-12-15, 0d
    section Finalisation du Challenge
    Vérifier puissance et comptage final :i, 2026-12-18, 6d
    Bilan technique et marge de correction :j, 2026-12-28, 4d
    Fin de la phase d’optimisation AIDGE :milestone, j2, 2026-12-31, 0d
    Préparer et répéter la démo du Challenge :k, 2027-01-04, 10d
    Soutenance du Challenge AIDGE :milestone, j3, 2027-01-14, 0d
```

| Code | Tâche ou jalon | Période | Après | État |
|---|---|---|---|---|
| A | Cadrage et besoins | 1 oct. au 9 oct. | — | Réalisé |
| B | Données, entraînement et tests PC | 12 oct. au 26 nov. | A | Réalisé |
| C | Caméra et prototype de comptage | 17 nov. au 30 nov. | A | Réalisé |
| D | Export INT8 et validation sur Colibry | 1 déc. | B, C | Réalisé |
| E | Mesure électrique au shunt | 2 déc. au 7 déc. | D | Prévu |
| F | Essais de comptage sur passages réels | 2 déc. au 9 déc. | D | Prévu |
| G | Ajuster mouvement, cadence et veille | 10 déc. au 17 déc. | E, F | Prévu |
| H | Préparer les slides et le rapport de cours | 2 déc. au 14 déc. | — | Prévu |
| J1 | Présentation de management | 15 déc. | H | Jalon |
| I | Vérifier puissance et comptage final | 18 déc. au 23 déc. | G | Prévu |
| J | Bilan technique et marge de correction | 28 déc. au 31 déc. | I | Prévu |
| J2 | Fin de la phase d’optimisation AIDGE | 31 déc. | J | Jalon |
| K | Préparer et répéter la démo du Challenge | 4 janv. au 13 janv. | J2 | Prévu |
| J3 | Soutenance du Challenge AIDGE | 14 janv. | K | Jalon |

La **présentation de management** a lieu le **15 décembre 2026 à 13 h 30 en C301**, avec trois minutes par personne. La phase d’optimisation se termine le **31 décembre 2026**. La soutenance du Challenge a été annoncée pour le **14 janvier 2027**.

## Registre des risques

La probabilité (P) et l’impact (I) sont notés de 1 à 3 (faible, moyen, fort). La criticité est le produit P × I. Un score de 6 à 9 est prioritaire, de 3 à 4 est à surveiller et de 1 à 2 est faible.

| ID | Risque | Conséquence | P | I | P × I | Action prévue | Pilote proposé | Revue | État |
|---|---|---|---:|---:|---:|---|---|---|---|
| R1 | Puissance mesurée au-dessus de 5 mW ou résultat trop incertain | La cible énergétique ne peut pas être démontrée. | 3 | 3 | **9** | Mesurer carte et caméra au shunt au repos et en passage. Si le seuil est dépassé, ajuster la cadence et la veille puis remesurer. | Mebarki Ilian | 7 déc. | Mesure à faire |
| R2 | Comptage erroné lors de passages rapprochés | Des entrées ou sorties sont oubliées ou comptées deux fois. | 3 | 3 | **9** | Faire des passages simples, des duos, des demi-tours et des arrêts. Comparer les compteurs à un relevé manuel. | El Baroud Elias | 9 déc. | Essais à faire |
| R3 | Capture bloquée ou passage manqué après une mise en veille | L’économie d’énergie compromet la disponibilité. | 3 | 3 | **9** | Rejouer les images ignorées et vérifier le réveil périodique. Utiliser le mode continu si la correction bloque encore. | Mebarki Ilian | 10 déc. | Correctif à vérifier |
| R4 | Créneau labo ou carte indisponible | La mesure énergétique peut manquer au rendu du 15 déc. | 2 | 3 | **6** | Bloquer un créneau avec le Siglent, préparer le shunt et sauvegarder le firmware. Conserver un créneau de rattrapage. | El Gaamouch Aïssa | 4 déc. | Créneau à confirmer |
| R5 | Détection moins bonne sur une nouvelle porte | Le F1 mesuré sur images ne se retrouve pas en conditions variées. | 2 | 3 | **6** | Tester une porte indépendante et deux éclairages. Isoler ces séquences de l’entraînement et relever les erreurs. | El Baroud Elias | 9 déc. | Tests à étendre |
| R6 | Rechargement ou démarrage Colibry instable | La démonstration peut s’interrompre. | 2 | 3 | **6** | Répéter le chargement SRAM et documenter la procédure Wait Start. Garder la version fonctionnelle pour la démo. | Mebarki Ilian | 14 déc. | Procédure disponible |
| R7 | Retard des supports de présentation | Le rapport ou la répétition peut rester incomplet. | 2 | 2 | **4** | Rédiger en parallèle des essais. Figer les slides le 14 déc. avec les résultats disponibles et les points encore ouverts. | El Gaamouch Aïssa | 14 déc. | Rédaction prévue |
| R8 | Diffusion de captures ou du SDK privé | Le partage peut exposer des images ou des ressources protégées. | 1 | 3 | **3** | Relire les fichiers avant diffusion. Partager les résultats agrégés et garder les captures et le SDK en privé. | El Gaamouch Aïssa | 14 déc. | Contrôle avant envoi |

La cotation et les pilotes sont proposés au 1er décembre. Le registre sera revu après la mesure de puissance et les essais de comptage.
