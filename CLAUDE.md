\# Contexte

Je suis étudiant ingénieur en IA (5e année). Projet de fin de module de Computer Vision :

"Système de surveillance vidéo intelligente : détection, suivi, comptage et alertes".

Niveau ingénieur : une application qui marche de bout en bout. Pas de recherche.



\# Délai : 2 jours maximum

Priorité à un MVP fonctionnel et démontrable. Tout ce qui n'est pas dans le MVP passe dans la section "Bonus" et ne se fait que s'il reste du temps.



\# MVP (obligatoire)

1\. Détection de personnes et véhicules avec RT-DETR (Ultralytics), avec YOLOv8 en comparaison rapide.

2\. Suivi multi-objets avec ByteTrack (via supervision ou Ultralytics).

3\. Comptage par ligne virtuelle et par zone.

4\. Alertes configurables : zone saturée, intrusion en zone interdite.

5\. Journal des événements en SQLite.

6\. Dashboard Streamlit : vidéo annotée, compteurs en direct, historique des alertes.

7\. Configuration par config.yaml (lignes, zones, seuils, modèle).

8\. README clair (installation, lancement, démo) et requirements.txt.



\# Bonus (seulement si le MVP est fini et poussé)

\- Benchmark RT-DETR vs YOLOv8 (FPS, et mAP sur un petit sous-ensemble).

\- Tests pytest sur le comptage et les alertes.

\- Dockerfile.

\- API FastAPI.

\- YOLO-World pour détecter des objets décrits par texte.



\# Contraintes techniques

\- Python 3.10+, PyTorch, Ultralytics, supervision, Streamlit, SQLite.

\- Code modulaire : detector.py, tracker.py, counter.py, alerts.py, database.py, app.py, config.yaml.

\- Doit tourner sur CPU pour la démo (modèles légers), GPU en option.

\- Pas de dépendance à internet pendant la démo.



\# Git (à faire dès le début)

\- Initialise le dépôt, ajoute un .gitignore (data/, \*.pt, \*.mp4, \_\_pycache\_\_, .venv, \*.db, .env).

\- Remote : <https://github.com/Ouassimgithub/smart-video-surveillance> (branche main).

\- Un commit clair par étape (messages en anglais, format "feat: ...", "fix: ...", "docs: ...").

\- Push après chaque étape terminée et testée, pas seulement à la fin.

\- Ne commit jamais : datasets, poids de modèles, vidéos lourdes, clés ou tokens. Documente leur téléchargement dans le README.

\- Si le push échoue (authentification), arrête-toi, explique le problème et dis-moi quoi faire. Ne contourne pas.

\- Fin de projet : tag v1.0 et README final à jour.



\# Planning

Jour 1 :

\-  arborescence, git, requirements, détection RT-DETR sur vidéo, push. tracking, comptage ligne et zone, push.

Jour 2 :

\- Matin : alertes, SQLite, dashboard Streamlit, push. README, test sur 2 ou 3 vidéos, préparation de la démo (vidéo de secours enregistrée), bonus si le temps le permet, tag v1.0.



\# Manière de travailler

1\. Commence par proposer un plan court et l'arborescence, puis attends ma validation (une seule validation, ensuite avance en autonomie).

2\. Teste chaque étape avant de passer à la suivante.

3\. Utilise une courte vidéo de test libre de droits, ou dis-moi laquelle placer dans data/.

4\. N'invente aucun résultat : tous les chiffres viennent de scripts exécutés.

5\. À la fin de chaque étape : résume ce qui marche, ce qui reste, les commandes de lancement, et confirme que le push est fait.



\# Données et stockage

\- Aucun entraînement : utiliser des poids pré-entraînés COCO (RT-DETR-L, YOLOv8n/s) téléchargés automatiquement par Ultralytics.

\- Machine : disque 1 To, 16 Go de RAM, CPU uniquement (pas de GPU NVIDIA).

\- Garder le stockage sous 15 Go : l'archive MOT17 complète (~5,5 Go) est acceptée. N'en extraire que 2 séquences (02 et 04), les convertir en .mp4 dans data/, garder gt.txt, puis supprimer l'archive et les images brutes.

\- Ne pas télécharger COCO ni VisDrone en entier. Pour le benchmark mAP, utiliser coco128 (téléchargement automatique).

\- data/, weights/, \*.pt, \*.mp4 restent dans .gitignore.



\# Exécution sur GPU (Colab / Kaggle)

\- Le développement se fait en local (CPU). Le code doit détecter le device automatiquement (cuda si disponible, sinon cpu) et accepter --device et --imgsz en ligne de commande.

\- Crée un script headless run\_pipeline.py : entrée = vidéo + config.yaml, sorties = vidéo annotée, base SQLite des événements, métriques (FPS, comptages) en JSON.

\- Crée notebooks/colab\_gpu.ipynb, utilisable sur Colab et Kaggle : clone du dépôt GitHub, pip install -r requirements.txt, téléchargement des poids, exécution de run\_pipeline.py sur GPU, sauvegarde des résultats (Google Drive ou téléchargement).

\- Le dashboard Streamlit doit pouvoir charger des résultats pré-calculés (vidéo annotée + SQLite) en plus du mode live local.

\- Le benchmark (FPS, mAP) doit tourner sur GPU via le notebook, et les chiffres être enregistrés dans results/benchmark.md.

\- Aucune dépendance à internet ni à Colab pendant la démo.

- Chaque zone et chaque ligne de config.yaml a sa propre liste "classes" : les compteurs et alertes ne comptent que ces classes. La vérité terrain MOT17 ne valide que les personnes.

\# Premier pas

Crée l'arborescence, le .gitignore, requirements.txt et config.yaml d'exemple, fais le premier commit et le push, puis écris le script qui lance RT-DETR sur une vidéo et produit une vidéo annotée. Explique-moi comment le tester.

