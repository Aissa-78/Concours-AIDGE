# FlowSense · Challenge AIDGE 2026

FlowSense détecte et compte les passages à une porte. La caméra et le modèle INT8 tournent sur la ColibryNPU. L’objectif est de maintenir la surveillance sous **5 mW en moyenne** et de conserver uniquement les compteurs en fonctionnement autonome.

## Démarrer

| Pour faire quoi | Où aller |
|---|---|
| Installer FlowSense | [Guide Windows, Linux et Mac](Documentation/Demarrage/Windows_Linux_complet.md) |
| Ouvrir l’interface vidéo YOLO | [Windows](FlowSense_Windows.bat) · [Linux](FlowSense_Linux.sh) · [Mac](FlowSense.command) |
| Tester le modèle de l’équipe | [Test ONNX sur une image](Documentation/Demarrage/Windows_Linux_complet.md#tester-notre-détecteur-onnx) · [Modèle de référence](models/FlowSense_miroir_lumiere_v1.onnx) |
| Accéder aux vidéos et réentraîner | [Dataset privé et commandes Aidge](dataset/DATASET.md) · [Guide d’entraînement](Documentation/Entrainement/Guide_entrainement_FlowSense.md) |
| Brancher la caméra Colibry | [Procédure Mac](Documentation/Colibry/Connexion_Colibry_Mac.md) · [Procédures Windows et Linux](Documentation/Demarrage/Windows_Linux_complet.md) |

Le dépôt contient les outils et le modèle ONNX de référence. Les captures, le dataset d’équipe et les fichiers de chargement ASYGN se récupèrent via le partage privé et le portail ASYGN. Le flux USB de la caméra a été vérifié sur Mac. Les tests automatiques Windows et Linux portent sur le code et l’installation logicielle.

## Où en est le projet

- **Modèle `0x6917`** · F1 de **86,76 %** sur la Colibry, sur 115 images, contre **87,41 %** avec Aidge CPU INT8. Ce score concerne la détection sur image.
- **Surveillance automatique** · Le passage de **2 FPS à 5 FPS** a compté **1 entrée et 1 sortie** sur un aller-retour réel.
- **Puissance** · Environ **7,73 mW** en surveillance et **8,09 mW** en suivi, à partir des relevés au shunt. L’objectif de **5 mW** reste à atteindre. [Bilan des essais et script de mesure](Documentation/Colibry/Optimisation_energie_Colibry.md#essais-du-8-décembre-2026)

## Organisation du dépôt

| Dossier | Contenu |
|---|---|
| [`Documentation/`](Documentation/README.md) | Guides de démarrage, entraînement, carte Colibry et gestion du projet |
| [`src/`](src/) · [`scripts/`](scripts/) | Application, traitement des images et outils du projet |
| [`models/`](models/) · [`dataset/`](dataset/DATASET.md) | Modèle ONNX de référence et accès au jeu de données |
| [`configs/`](configs/README.md) · [`tests/`](tests/) | Configurations de porte et tests automatisés |
| [`a_verifier/`](a_verifier/README.md) | Anciens essais, pièces de cadrage et scripts expérimentaux |

[Planning et registre des risques](Documentation/Projet/Gestion_de_projet_FlowSense.md) · [Historique des essais](a_verifier/Essais/Historique_essais.md) · [Modèles du 22 au 25 novembre](https://github.com/Aissa-78/Concours-AIDGE/releases/tag/flowsense-modeles-2026-11-26)

## Équipe

Elias El Baroud · Aïssa El Gaamouch · Rayan Mahi · Ilian Mebarki
