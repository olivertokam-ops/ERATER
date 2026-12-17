# ERATER

Ce dépôt contient le prototype de l'application **ERATER**, un système de vision par ordinateur temps réel conçu pour la détection d'objets, le suivi des personnes, le calcul du temps de présence (*dwell time*), l'estimation de proximité 2D et la journalisation des événements.

## 1. Organisation du projet

Le dépôt est structuré de la manière suivante :

- **`main.py`** : Point d'entrée principal contenant la classe `VisionThesisSystem` (capture webcam, inférence YOLOv8n, suivi persistant, analyse spatiale/temporelle, appel asynchrone au VLM et affichage HUD).
- **`config.json`** : Fichier de configuration externe permettant de modifier les paramètres clés sans toucher au code source (indice caméra, résolution, seuil de proximité, classe cible, délai de tolérance de perte de suivi et nom du fichier de logs).
- **`requirements.txt`** : Liste des dépendances Python nécessaires à l'exécution du projet.
- **`benchmark_metrics.csv`** : Fichier généré automatiquement enregistrant les performances techniques (toutes les 5 frames) : numéro de frame, horodatage, FPS, latence d'inférence YOLO (ms) et nombre d'objets suivis.
- **`events_log.csv`** : Fichier généré automatiquement enregistrant les événements métier (uniquement lors des changements d'état) : apparitions, alertes de proximité, fins d'alerte et pertes de suivi.

## 2. Format des paramètres (`config.json`)

```json
{
    "camera_index": 0,
    "frame_width": 640,
    "frame_height": 480,
    "proximity_threshold_percent": 25.0,
    "target_class": "person",
    "max_lost_seconds": 3.0,
    "events_csv": "events_log.csv"
}](https://github.com/olivertokam-ops/ERATER.git)
   cd ERATER

2. **
