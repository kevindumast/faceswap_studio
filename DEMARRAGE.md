# Démarrer Faceswap Studio

Il faut **3 terminaux PowerShell, qui restent ouverts** pendant toute l'utilisation.

## 1. L'API (Python)

```powershell
cd C:\Users\kevin.dumast\Documents\behero
.venv\Scripts\python.exe -m app.api.main
```

Doit afficher : `Uvicorn running on http://127.0.0.1:8000`

## 2. Le worker (Python : calcule les rendus)

```powershell
cd C:\Users\kevin.dumast\Documents\behero
.venv\Scripts\python.exe -m app.worker.main
```

Doit afficher : `Worker prêt, en attente de jobs…`

## 3. Le front (site web)

```powershell
cd C:\Users\kevin.dumast\Documents\behero\app\web
npm run dev
```

Doit afficher : `Local: http://127.0.0.1:5173/` → ouvrir cette adresse dans le navigateur.

## Tout lancer d'un coup

```powershell
cd C:\Users\kevin.dumast\Documents\behero
.\scripts\dev.ps1
```

Ouvre les 3 fenêtres et le navigateur. Si PowerShell refuse d'exécuter le script :

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\dev.ps1
```

## Envoyer depuis l'iPhone

AirDrop ne va que vers un Mac : à la place, bouton **Depuis le téléphone** (étape Vidéo, et bibliothèque de personnes
pour les photos). Il affiche un QR code : l'appareil photo de l'iPhone l'ouvre dans Safari, on choisit la vidéo ou
les photos, et elles arrivent dans l'appli. Le téléphone doit être sur le **même Wi-Fi** que le PC.

Seul un petit serveur d'envoi écoute sur le Wi-Fi (port 8001, section `phone` de `config.yaml`) : il ne fait que
recevoir, avec la clé du QR code. « Nouveau QR code » invalide les anciens liens. Si l'iPhone n'arrive pas à ouvrir
la page : autoriser Python dans le pare-feu de Windows (fenêtre proposée au premier lancement de l'API).

## Carte graphique (plus rapide)

Avec `device: auto` dans `config.yaml`, l'appli utilise **automatiquement la carte graphique** si elle est installée,
sinon le CPU. Sur ce PC (MX450 + Iris Xe) : environ **5× plus rapide** qu'en CPU, image identique.

Activer (à faire une fois, **API et worker arrêtés**) :

```powershell
cd C:\Users\kevin.dumast\Documents\behero
.\scripts\activer_gpu.ps1
```

Revenir au CPU : `.\scripts\activer_gpu.ps1 -Cpu`

La pastille en haut à droite du site indique le moteur utilisé : « Moteur prêt · Carte graphique · MX450 + Iris Xe ».
À relancer après une réinstallation des dépendances (`uv pip install -e .`), qui remet la version CPU.

### Profil de matériel (un réglage par PC)

Pastille du moteur → « Profil de ce PC » :

- **Portable MX450 + Iris Xe (réglages d'origine)** : le défaut, prudent pour une carte de 2 Go.
- **Pleine puissance (Core Ultra + Arc, 64 Go)** : tout sur la carte, y compris le niveau 3 (tête entière) et la netteté.

Le choix est enregistré dans `data/profil_moteur.txt` sur ce PC uniquement : les autres PC gardent le leur.
Les réglages de chaque profil sont dans `config.yaml`, section `profiles`.

## GPU distant ZeroGPU (optionnel)

Un Space privé sur Hugging Face (GPU 48 Go, 5 min/jour en gratuit, 40 en PRO). Indispensable pour le niveau 4.
Une fois branché, la case « Utiliser le GPU » apparaît à l'étape Rendu : **décochée par défaut, à cocher à chaque rendu**.

1. Crée un jeton `write` : https://huggingface.co/settings/tokens
2. Déploie ton Space privé (API et worker peuvent tourner) :

```powershell
cd C:\Users\kevin.dumast\Documents\behero
.venv\Scripts\python.exe scripts\deploy_space.py --space ton-pseudo/faceswap-gpu --save
```

3. Attends la construction (5 à 15 min la première fois), puis dans l'appli : pastille du moteur (en haut) → « Tester la connexion ».

Relancer la même commande met le Space à jour après une modification du code.

### Niveau 4 · personne entière (2e Space)

Le niveau 4 (corps, habits et gestuelle remplacés) tourne sur un **second** Space privé, avec Wan2.2-Animate-14B.
Un compte gratuit peut héberger ces 2 Spaces ; ils partagent le même jeton, la même clé et le même quota quotidien.

```powershell
.venv\Scripts\python.exe scripts\deploy_space.py --kind character --space ton-pseudo/faceswap-character --save
```

- Premier démarrage long : installation + ~57 Go de modèle, compter **20 à 40 min**. Puis Moteur → « Tester le Space du niveau 4 ».
- Coût : ≈ 2 min de GPU pour 5 s en 360p (≈ 2 clips par jour en gratuit), environ le double en 480p. 10 s maximum par rendu.
- Pour un bon résultat : une **photo en pied** de la personne (habits visibles) dans la bibliothèque, et une seule personne
  associée à l'étape Visages.
- Après une longue inactivité, le Space s'endort : le premier rendu suivant attend qu'il recharge son modèle.

### Niveau 4 sur ce PC (profil « Pleine puissance »)

Sur le PC Core Ultra + Arc (64 Go), Wan2.2-Animate tourne aussi en local, sans quota, en **480p ou 720p** : à l'étape
Rendu, « Où générer la personne » → « Sur ce PC ». C'est long (mesuré : ≈ 4 min par seconde de vidéo en 480p, ≈ 15 min
en 720p), donc fait pour tourner la nuit : les rendus lancés s'enchaînent, et si la carte décroche (DEVICE_LOST),
ComfyUI est relancé et le calcul reprend au bloc de 77 images interrompu. Worker redémarré : le rendu repart tout seul.

- L'installation Wan (ComfyUI + PyTorch XPU, ~45 Go de modèles, prétraitement) vit hors du dépôt, dans le dossier
  `levels.character.local.root` de config.yaml (`C:\Users\DevPrimaval\Documents\wan_test`). L'appli lance
  `scripts\wan_local.py` avec le Python de ce dossier, et démarre/arrête ComfyUI elle-même (journal : `data\comfyui.log`).
- Avant un rendu de nuit : mise en veille de Windows sur « Jamais », fichier d'échange géré par le système (la carte
  utilise la RAM : jusqu'à ~70 Go en 720p), et pas d'autre appli gourmande ouverte.

## Arrêter

`Ctrl + C` dans chaque terminal (ou fermer les fenêtres).

## Si ça ne marche pas

| Ce que le site affiche | Cause | Quoi faire |
|---|---|---|
| « API hors ligne » | le terminal 1 n'est pas lancé ou a planté | relancer la commande 1 et lire l'erreur affichée |
| « Worker arrêté » (rendus bloqués « En attente ») | le terminal 2 n'est pas lancé | relancer la commande 2 (**un seul** worker à la fois) |
| « Modèles manquants » | poids non téléchargés | `.venv\Scripts\python.exe scripts\download_models.py` |
| « ffmpeg manquant » | ffmpeg non installé | `winget install Gyan.FFmpeg` |
| Le site ne s'ouvre pas | le terminal 3 n'est pas lancé | relancer la commande 3 |

- `No module named app` : la commande n'a pas été lancée depuis le dossier `behero` (faire le `cd` d'abord).
- `Port 5173 is in use, trying another one…` : un autre front tourne déjà. Utiliser l'adresse affichée (ex. `5174`) ou fermer l'ancien terminal.
