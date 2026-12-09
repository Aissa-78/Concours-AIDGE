# Validation énergétique de FlowSense sur Colibry

Mise à jour du 9 décembre 2026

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

Le traitement depuis l’image reçue jusqu’au résultat de comptage prend environ 27,61 ms en continu, hors acquisition et transmission UART. Lors du premier essai mouvement, le chargeur d’images de la NPU attendait une nouvelle inférence après une image ignorée. La variante suivante réarme le chargeur explicitement dans ce cas. Les essais du 8 décembre détaillent la correction qui a permis de reprendre l’acquisition.

## Validation du comptage et de la puissance

- Relever les passages attendus et observés pour chaque sens, y compris les duos. Tester à paramètres identiques puis changer une optimisation à la fois.
- Mesurer la carte et sa caméra avec un shunt série et un oscilloscope. Mesurer simultanément la chute de tension sur le shunt et la tension aux bornes de la carte. Calculer le courant par la loi d’Ohm et intégrer la puissance sur des fenêtres comparables de repos, de passages et de charge mixte.
- La cible de 5 mW nécessite une mesure électrique du système complet avec une marge compatible avec l’incertitude. La cadence élevée démontrée et l’estimation NPU ne suffisent pas à retenir un profil.

[Aidge PTQ](https://eclipse.dev/aidge/source/Tutorial/ptq.html) · [Nordic PPK2 en mode source](https://docs.nordicsemi.com/r/bundle/ug_ppk2/page/ug/ppk/measure_current_source_meter.html)

## Essais du 8 décembre 2026

### Comptage en RAM

Le modèle INT8 `0x6917` et la calibration de la porte ont été gardés pendant les essais. Sur les profils de mesure, la caméra fournit les images à la Colibry et aucun aperçu n’est envoyé au PC. Le premier appui sur S2 remet les compteurs d’entrée et de sortie à zéro et démarre la session. Le second fige les compteurs et envoie un seul bilan par USB, après la fenêtre de mesure.

Les deux premiers relevés du profil mouvement ont donné 0 entrée et 0 sortie. Le diagnostic a montré 20 images avant S2, puis aucune image reçue pendant l’aller-retour. L’acquisition a repris après avoir réactivé les horloges de la caméra avant de réarmer le chargeur d’entrée sur les images sans inférence. Au premier essai corrigé, la carte a traité 64 images, dont 31 avec une détection de personne, et elle a compté 1 entrée et 1 sortie. La version de mesure corrigée a ensuite renvoyé 1 entrée et 1 sortie sur un autre aller-retour.

Le profil automatique garde la caméra à 2 FPS quand la scène est calme et passe à 5 FPS dès qu’un changement est détecté. Un contrôle périodique maintient la surveillance. Le profil revient à 2 FPS après environ trois secondes sans activité. Lors de l’essai sur carte, il a traité 45 images en surveillance et 109 en suivi, lancé 132 inférences, effectué deux transitions vers 5 FPS et compté 1 entrée et 1 sortie. Le [filtre de mouvement](../../src/colibry_motion_gate.h) correspond à la logique utilisée par ce profil. Les passages rapides et les duos restent à tester avec cette cadence automatique.

### Relevés électriques

Les valeurs en mV ont été relevées aux bornes d’un shunt de 10 Ω placé à la place du cavalier J1 de la sonde, avec l’USB comme source d’alimentation. La puissance de la petite carte est calculée en prenant 3,30 V en amont et en retirant la chute du shunt pour estimer sa tension d’entrée. Le courant vaut `V_shunt / R` et la puissance vaut `V_carte × I`.

| Profil et état | Relevé du shunt | Puissance calculée | Comptage observé |
|---|---:|---:|---|
| Continu à 5 FPS | 27,0 mV | 8,84 mW | 3 entrées, 3 sorties |
| Mouvement corrigé, cadence d’acquisition fixe | 24,0 mV | 7,86 mW | 1 entrée, 1 sortie |
| Veille S2, acquisition et inférences arrêtées | 23,5 mV | 7,70 mW | Hors session |
| Veille S2, session active | 24,5 mV | 8,02 mW | 1 entrée, 1 sortie |
| Cadence automatique, surveillance à 2 FPS | 23,6 mV | 7,73 mW | 1 entrée, 1 sortie sur la session complète |
| Cadence automatique, suivi à 5 FPS | 24,7 mV | 8,09 mW | Même session |

Le nombre de passages diffère entre plusieurs essais. Pour attribuer un gain à un seul changement, rejouer les mêmes passages, pendant la même durée et avec la même alimentation. Relever la tension d’entrée de la carte et répéter la mesure pour confirmer les écarts de l’ordre du millivolt. En scène vide, le relevé à 2 FPS reste proche des 23,5 mV mesurés après l’arrêt de l’acquisition. La cible de 5 mW correspond à environ **15 mV** au shunt dans ce montage. Les valeurs de ce tableau décrivent la carte de développement alimentée par la sonde. L’essai autonome reste à faire.

Le profil expérimental qui coupe les horloges entre les images a démarré en RAM. La liaison USB s’est interrompue avant le retour des compteurs. Le réveil sur le signal de la caméra et le gain électrique restent à vérifier. Le profil automatique 2–5 FPS sans cette veille sert de référence pour la prochaine comparaison.

### Refaire le calcul sous Windows, Linux ou Mac

Le [script de calcul](../../scripts/calculer_puissance_colibry.py) utilise uniquement la bibliothèque standard de Python. Pour une mesure simultanée des deux côtés du shunt, exporter un CSV avec les colonnes `temps_s,amont_V,carte_V` et des points décimaux. Le script intègre `V(t) × I(t)` sur la durée de la trace. Utiliser la valeur réelle du shunt et, si nécessaire, le décalage relevé avec les deux pointes au même potentiel.

```bash
python scripts/calculer_puissance_colibry.py mesure.csv --shunt-ohm 10
```

Sur Mac et Linux, utiliser `python3` si `python` est absent. Le résultat donne la puissance moyenne, l’énergie, le courant moyen et la tension minimale à l’entrée de la carte. Pour les essais matériels, le SDK et les fichiers de chargement se récupèrent via les [ressources ASYGN](https://asygn.com/colibry-resources/) et le partage privé de l’équipe. Les mesures sur carte décrites ici ont été réalisées sur Mac.
