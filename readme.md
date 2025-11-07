# 🚀 Projet de Classification de Chiffres Manuscrits avec DVC

**Auteur :** BELEMCOABGA Rosteim Falleiz  
**Date :** 2025  
**Description :** Pipeline ML reproductible pour la classification des chiffres MNIST utilisant DVC (Data Version Control)

## 📋 Table des Matières

- [🎯 Aperçu du Projet](#-aperçu-du-projet)
- [🏗️ Architecture du Projet](#️-architecture-du-projet)
- [⚙️ Prérequis](#️-prérequis)
- [🚀 Installation et Configuration](#-installation-et-configuration)
- [🔧 Utilisation](#-utilisation)
- [📊 Pipeline DVC](#-pipeline-dvc)
- [🔬 Expérimentations](#-expérimentations)
- [📈 Résultats](#-résultats)
- [🛠️ Structure du Code](#️-structure-du-code)
- [🤝 Contribution](#-contribution)
- [📄 Licence](#-licence)

## 🎯 Aperçu du Projet

Ce projet démontre l'utilisation de **DVC (Data Version Control)** pour créer un pipeline de machine learning reproductible. Le système classifie les chiffres manuscrits du dataset MNIST avec une architecture de réseau de neurones simple.

### ✨ Fonctionnalités Principales

- ✅ **Versioning des données** avec DVC
- ✅ **Pipeline reproductible** avec dépendances automatiques
- ✅ **Gestion des hyperparamètres** centralisée
- ✅ **Tracking des métriques** et comparaison
- ✅ **Expérimentations systématiques** avec DVC Experiments
- ✅ **Stockage distant** des données et modèles

## 🏗️ Architecture du Projet
digit_classifier/
├── data/
│   ├── raw/               # Données brutes MNIST (versionnées)
│   └── processed/         # Données préparées (générées)
├── src/                   # Code source
│   ├── download_data.py   # Téléchargement des données
│   ├── preprocess.py      # Prétraitement des données
│   ├── train.py           # Entraînement du modèle
│   └── evaluate.py        # Évaluation du modèle
├── models/                # Modèles entraînés
├── metrics/               # Métriques et résultats
├── logs/                  # Logs d'entraînement
├── params.yaml            # Configuration et hyperparamètres
├── dvc.yaml               # Définition du pipeline DVC
├── dvc.lock               # Snapshots du pipeline
├── requirements.txt       # Dépendances Python
└── README.md              # Cette documentation
## ⚙️ Prérequis

- Python 3.10+
- DVC 3.5+
- Git
- PyTorch 2.3+
- 1GB d'espace disque libre

## 🚀 Installation et Configuration

### 1. Cloner le projet
```bash
git clone <url-du-projet>
cd digit_classifier
```

### 2. Installer les dépendances

pip install -r requirements.txt

### 3. Initialiser DVC
``` bash
dvc init
git commit -m "Initialize DVC" 
```

## 🔧 Utilisation
### 🎯 Premier Lancement Complet
``` bash
# Télécharger les données
python src/download_data.py

# Versionner les données avec DVC
dvc add data/raw/
git add data/raw.dvc .gitignore
git commit -m "Add MNIST dataset"

# Lancer le pipeline complet
dvc repro

# Sauvegarder l'état initial
git add .
git commit -m "First complete pipeline run"
dvc push
```

### 🔄 Relancer le Pipeline
``` bash
# Relancer tout le pipeline
dvc repro

# Relancer une étape spécifique
dvc repro prepare
dvc repro train
dvc repro evaluate

# Vérifier l'état du pipeline
dvc status
dvc dag 
```


## 🔬 Expérimentations

### Lancer des Expériences

``` bash

# Tester différents learning rates
dvc exp run -S train.learning_rate=0.1
dvc exp run -S train.learning_rate=0.0001

# Tester différentes architectures
dvc exp run -S train.hidden_size=256
dvc exp run -S train.hidden_size=64

# Combinaisons d'hyperparamètres
dvc exp run -S train.learning_rate=0.01 -S train.hidden_size=512

# Recherche par grille
dvc exp run -S "train.learning_rate=0.1,0.01,0.001" -S "train.batch_size=32,64,128"
```
### Visualiser les Résultats
``` bash
# Voir toutes les expériences
dvc exp show

# Trier par métrique
dvc exp show --sort-by metrics.test_accuracy

# Comparer les métriques
dvc metrics diff

# Appliquer la meilleure expérience
dvc exp apply <exp-id>
```

### Commandes de Visualisation

``` bash
# Voir les métriques courantes
dvc metrics show

```
