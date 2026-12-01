# Validation énergétique de FlowSense sur Colibry

## Référence du 1er décembre 2026

Le modèle de référence reçoit une image de 160 × 120 pixels en niveaux de gris. La quantification Aidge PTQ INT8 est calibrée sur 64 images du lot d’entraînement. Les évaluations CPU utilisent une confiance de 0,35 et un seuil de correspondance IoU de 0,50.

| Lot | F1 FP32 | F1 INT8 CPU |
|---|---:|---:|
| Validation, 154 images | 75,00 % | 73,82 % |
| Test, 115 images | 85,71 % | 87,41 % |

Sur le lot de test, INT8 CPU produit 59 vrais positifs, 2 faux positifs et 15 faux négatifs. Le lot comprend 74 annotations et 24 vidéos. Il sert à comparer les rectangles entre versions. Il ne contient pas de scène à plusieurs personnes.

L’export Colibry produit le modèle `0x6917`, 50 496 octets de configuration et une estimation de 55,3 µJ par inférence à 0,8 V. La reproduction de l’export a donné un bitstream identique. Ces chiffres proviennent du compilateur.

| Inférences/s | Puissance NPU calculée avec l’estimation du compilateur |
|---:|---:|
| 2 | 0,111 mW |
| 5 | 0,277 mW |
| 10 | 0,553 mW |
| 15 | 0,830 mW |

## Comparaison sur la ColibryNPU

Le modèle `0x6917` a été chargé en SRAM. Les 115 entrées et les 115 sorties de la carte ont passé les contrôles CRC de transfert. Les sorties de la carte et du CPU ont été décodées par le même évaluateur.

| Sur les mêmes 115 images | Vrais positifs | Faux positifs | Faux négatifs | F1 |
|---|---:|---:|---:|---:|
| Aidge CPU INT8 | 59 | 2 | 15 | 87,41 % |
| Colibry NPU INT8 | 59 | 3 | 15 | 86,76 % |

Le nombre de rectangles est le même sur 112 images sur 115. La durée du calcul seul est de 25,53 ms à 40 MHz, sur un essai de chronométrage séparé de trois entrées. La Flash n’a pas été modifiée.

## Profils de firmware

Les profils distincts ont été compilés pour EvalboardTiny et les segments ont été vérifiés dans la SRAM. Le firmware de démonstration précédent a été sauvegardé. Les versions d’essai conservent la caméra monochrome, son orientation et la calibration de porte.

- Exécution continue aux cadences demandées de 2, 5, 10 et 15 FPS, avec un contrôle supplémentaire à 4 FPS.
- Déclenchement sur mouvement aux quatre cadences. Un échantillonnage de 300 pixels compense les variations globales de luminosité. Une détection de mouvement maintient l’IA active environ une seconde. Une personne déjà détectée prolonge ce maintien. Un contrôle périodique vérifie l’image au repos.
- Attente sur interruption, mode de veille SDK pendant l’inférence et essai du diviseur d’horloge NPU par deux. Les profils dédiés à la mesure désactivent la télémétrie, l’aperçu et le voyant pendant le comptage.

Sur ordinateur, 32 scénarios synthétiques de suivi ont passé les assertions aux quatre cadences. Ils couvrent l’immobilité, une entrée, une sortie et deux passages simultanés en sens opposés avec des rectangles connus. La capacité de la caméra et du réseau à détecter de vraies personnes reste à mesurer avec ces profils.

## Cadence mesurée avec la caméra embarquée

Le test enchaîne les quatre réglages avec un seul chargement SRAM. Les cadences sont calculées en rapprochant les compteurs d’images et d’inférences des temps de réception de la télémétrie. Chaque phase publiée couvre environ quatre à six secondes après transition.

| Cadence demandée | Capture réelle | Inférences réelles en continu |
|---:|---:|---:|
| 2 FPS | 1,96 FPS | 1,96/s |
| 5 FPS | 4,90 FPS | 4,90/s |
| 10 FPS | 9,80 FPS | 9,80/s |
| 15 FPS | 14,71 FPS | 14,71/s |

Le traitement depuis l’image reçue jusqu’au résultat de comptage prend environ 27,61 ms en continu, hors acquisition et transmission UART. Lors du premier essai mouvement, le chargeur d’images de la NPU attendait une nouvelle inférence après une image ignorée. La variante suivante réarme le chargeur explicitement dans ce cas. Son évaluation sur la carte reste à effectuer.

## Validation du comptage et de la puissance

- Relever les passages attendus et observés pour chaque sens, y compris les duos. Tester à paramètres identiques puis changer une optimisation à la fois.
- Mesurer la carte et sa caméra avec un shunt série et un oscilloscope. Mesurer simultanément la chute de tension sur le shunt et la tension aux bornes de la carte. Calculer le courant par la loi d’Ohm et intégrer la puissance sur des fenêtres comparables de repos, de passages et de charge mixte.
- La cible de 5 mW nécessite une mesure électrique du système complet avec une marge compatible avec l’incertitude. La cadence élevée démontrée et l’estimation NPU ne suffisent pas à retenir un profil.

[Aidge PTQ](https://eclipse.dev/aidge/source/Tutorial/ptq.html) · [Nordic PPK2 en mode source](https://docs.nordicsemi.com/r/bundle/ug_ppk2/page/ug/ppk/measure_current_source_meter.html)
