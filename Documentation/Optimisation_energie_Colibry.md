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

## Profils de firmware

Les profils distincts ont été compilés pour EvalboardTiny et les segments ont été vérifiés dans la SRAM. Le firmware de démonstration précédent a été sauvegardé. Les versions d’essai conservent la caméra monochrome, son orientation et la calibration de porte.

- Exécution continue aux cadences demandées de 2, 5, 10 et 15 FPS, avec un contrôle supplémentaire à 4 FPS.
- Déclenchement sur mouvement aux quatre cadences. Un échantillonnage de 300 pixels compense les variations globales de luminosité. Une détection de mouvement maintient l’IA active environ une seconde. Une personne déjà détectée prolonge ce maintien. Un contrôle périodique vérifie l’image au repos.
- Attente sur interruption, mode de veille SDK pendant l’inférence et essai du diviseur d’horloge NPU par deux. Les profils dédiés à la mesure désactivent la télémétrie, l’aperçu et le voyant pendant le comptage.

Sur ordinateur, 32 scénarios synthétiques de suivi ont passé les assertions aux quatre cadences. Ils couvrent l’immobilité, une entrée, une sortie et deux passages simultanés en sens opposés avec des rectangles connus. La capacité de la caméra et du réseau à détecter de vraies personnes reste à mesurer avec ces profils.

## Mesures à effectuer sur carte

1. Charger la version d’essai en SRAM. Comparer les sorties NPU aux sorties INT8 CPU sur les mêmes images avec le même décodage. Relever le F1, les écarts de logits et la latence.
2. Mesurer la cadence de capture et d’inférence via les compteurs embarqués. Relever le nombre de passages attendus et observés pour chaque sens, y compris les duos. Tester à paramètres identiques puis changer une optimisation à la fois.
3. Mesurer la consommation au point d’alimentation prévu par le guide du kit, sur la carte et sa caméra, avec une seule source d’alimentation. Utiliser des fenêtres comparables de repos, de passages et de charge mixte. Calculer la puissance moyenne à partir de la tension et du courant, en précisant l’incertitude de mesure. Le mode de mesure désactive l’aperçu et la LED de comptage.
4. Retenir un profil qui respecte la cible de puissance et donne des résultats fiables sur les passages. La cible de 5 mW nécessite une mesure électrique du système complet.

[Aidge PTQ](https://eclipse.dev/aidge/source/Tutorial/ptq.html) · [Nordic PPK2 en mode source](https://docs.nordicsemi.com/r/bundle/ug_ppk2/page/ug/ppk/measure_current_source_meter.html)
