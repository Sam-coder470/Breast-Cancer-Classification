# 🎗️ Breast Cancer Classification — Détection du Cancer du Sein

<p align="center">
  <img src="logo.jpeg" width="180" alt="Sam TOAFODE"/>
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10.11-blue?logo=python" alt="Python"/></a>
  <a href="https://scikit-learn.org/"><img src="https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikit-learn" alt="scikit-learn"/></a>
  <a href="https://jupyter.org/"><img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter" alt="Jupyter"/></a>
  <img src="https://img.shields.io/badge/Status-Complet-brightgreen" alt="Status"/>
</p>

---

## 📌 Objectif

Développer un modèle de **classification binaire supervisée** capable de prédire, à partir de mesures morphologiques extraites d'une biopsie mammaire, si une tumeur est :

- **B** — Bénigne ✅
- **M** — Maligne ⚠️

---

## 📂 Structure du projet

```
breast-cancer-classification/
│
├── data/
│   └── raw/
│       └── data.csv                  # Dataset brut (Kaggle - Wisconsin)
│
├── img/                              # Visualisations générées
│   ├── numeric_outliers.png
│   ├── roc_auc_curve_for_model_comparaison.png
│   └── ...
│
├── models/                           # Artefacts sauvegardés
│   ├── model_final.pkl               # Meilleur modèle (Régression Logistique)
│   ├── scaler.pkl                    # StandardScaler entraîné
│   └── features_names.pkl            # Liste des 15 features sélectionnées
│
├── Breast_Cancer_Classification.ipynb  # Notebook principal
├── requirements.txt
└── README.md
```

---

## 📊 Dataset

- **Source :** [Kaggle — Breast Cancer Wisconsin Data](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data)
- **Observations :** 569 patientes
- **Variables :** 30 features numériques + 1 variable cible (`diagnosis`)

Les features décrivent des **caractéristiques morphologiques des noyaux cellulaires** selon 3 statistiques (mean, se, worst) pour 10 mesures biologiques :

| Caractéristique | Description |
|---|---|
| `radius` | Distance centre-périphérie du noyau |
| `texture` | Variation des niveaux de gris |
| `perimeter` | Longueur du contour |
| `area` | Surface du noyau |
| `smoothness` | Régularité du contour |
| `compactness` | Densité de la forme (`perimeter² / area - 1`) |
| `concavity` | Profondeur des zones concaves |
| `concave points` | Nombre de points concaves |
| `symmetry` | Symétrie du noyau |
| `fractal_dimension` | Complexité géométrique du contour |

---

## ⚙️ Pipeline ML

```
Données brutes (30 features)
        ↓
Nettoyage & Encodage (LabelEncoder)
        ↓
Train/Test Split stratifié (80/20)
        ↓
StandardScaler (normalisation)
        ↓
Sélection de features — Mutual Information (15 features)
        ↓
Entraînement — Régression Logistique + Random Forest
        ↓
Optimisation — GridSearchCV
        ↓
Évaluation — Accuracy, Recall, F1, ROC-AUC
        ↓
Validation croisée — StratifiedKFold (5 folds)
        ↓
Prédiction nouveau patient
```

---

## 🏆 Résultats du meilleur modèle

Le **meilleur modèle est la Régression Logistique**, sélectionnée pour sa stabilité, son interprétabilité et ses performances supérieures.

| Métrique | Score |
|---|---|
| **ROC-AUC** | **1.000** |
| **Recall moyen (StratifiedKFold)** | **0.9320 ± 0.0314** |

> Le Random Forest a obtenu un AUC de 0.994, excellent mais inférieur à la régression logistique.

---

## 🔮 Prédire un nouveau patient

### 1. Charger les artefacts

```python
import joblib
import pandas as pd

model          = joblib.load('models/model_final.pkl')
scaler         = joblib.load('models/scaler.pkl')
features_names = joblib.load('models/features_names.pkl')
```

### 2. Utiliser la fonction de prédiction

```python
def predire_patients(patients, model, scaler, X_train_columns, features_names):
    if isinstance(patients, dict):
        patients = [patients]

    resultats = []
    print("=" * 65)
    print("         🏥  RAPPORT DE DIAGNOSTIC - CANCER DU SEIN")
    print("=" * 65)

    for i, patient in enumerate(patients, 1):
        patient_id = patient.get("id", f"Patient_{i}")
        features   = {k: v for k, v in patient.items() if k != "id"}
        df_p       = pd.DataFrame([features])

        manquantes = [col for col in X_train_columns if col not in df_p.columns]
        if manquantes:
            print(f"\n  ❌ {patient_id} — Features manquantes : {manquantes}")
            continue

        df_p      = df_p[X_train_columns]
        scaled    = scaler.transform(df_p)
        df_scaled = pd.DataFrame(scaled, columns=X_train_columns)
        selected  = df_scaled[features_names]

        prediction = model.predict(selected)[0]
        proba_M    = model.predict_proba(selected)[0][1]
        proba_B    = 1 - proba_M

        if proba_M >= 0.75:
            risque, couleur = "ÉLEVÉ",  "🔴"
        elif proba_M >= 0.40:
            risque, couleur = "MODÉRÉ", "🟡"
        else:
            risque, couleur = "FAIBLE", "🟢"

        label = "Maligne (M)" if prediction == 1 else "Bénigne (B)"
        emoji = "⚠️" if prediction == 1 else "✅"

        print(f"\n  👤 {patient_id}")
        print(f"  {'─' * 45}")
        print(f"  Diagnostic       : {emoji}  {label}")
        print(f"  Probabilité M    : {proba_M:.1%}  {'█' * int(proba_M * 20):<20}")
        print(f"  Probabilité B    : {proba_B:.1%}  {'█' * int(proba_B * 20):<20}")
        print(f"  Niveau de risque : {couleur} {risque}")

        resultats.append({
            "ID"            : patient_id,
            "Diagnostic"    : label,
            "Proba_Maligne" : round(proba_M, 4),
            "Proba_Benigne" : round(proba_B, 4),
            "Niveau_Risque" : risque,
        })

    if len(resultats) > 1:
        df_res  = pd.DataFrame(resultats)
        n_total = len(df_res)
        n_malin = (df_res["Diagnostic"] == "Maligne (M)").sum()
        n_benin = n_total - n_malin
        print(f"\n{'=' * 65}")
        print("  📊  RÉSUMÉ GLOBAL")
        print(f"{'─' * 65}")
        print(f"  Total patients analysés  : {n_total}")
        print(f"  ✅  Bénignes             : {n_benin}  ({n_benin/n_total:.0%})")
        print(f"  ⚠️   Malignes             : {n_malin}  ({n_malin/n_total:.0%})")
        print(f"{'=' * 65}\n")
        print(df_res.to_string(index=False))

    print(f"\n{'=' * 65}\n")
    return pd.DataFrame(resultats)
```

### 3. Exemple d'utilisation

```python
# Un seul patient
nouveau_patient = {
    'radius_mean': 18.5, 'texture_mean': 24.0, 'perimeter_mean': 120.0,
    'area_mean': 1000.0, 'smoothness_mean': 0.105, 'compactness_mean': 0.18,
    'concavity_mean': 0.22, 'concave points_mean': 0.11, 'symmetry_mean': 0.22,
    'fractal_dimension_mean': 0.065, 'radius_se': 0.75, 'texture_se': 2.5,
    'perimeter_se': 5.5, 'area_se': 120.0, 'smoothness_se': 0.010,
    'compactness_se': 0.060, 'concavity_se': 0.080, 'concave points_se': 0.030,
    'symmetry_se': 0.035, 'fractal_dimension_se': 0.006, 'radius_worst': 23.0,
    'texture_worst': 32.0, 'perimeter_worst': 155.0, 'area_worst': 1700.0,
    'smoothness_worst': 0.15, 'compactness_worst': 0.45, 'concavity_worst': 0.55,
    'concave points_worst': 0.22, 'symmetry_worst': 0.35, 'fractal_dimension_worst': 0.10
}

rapport = predire_patients(nouveau_patient, model, scaler, X_train.columns, features_names)

# Plusieurs patients (avec ID optionnel)
patients = [
    {"id": "Alice",   "radius_mean": 14.5, ...},
    {"id": "Bernard", "radius_mean": 20.1, ...},
]
rapport = predire_patients(patients, model, scaler, X_train.columns, features_names)

# Sauvegarder le rapport
rapport.to_csv("rapport_patients.csv", index=False)
```

---

## 🚀 Installation

```bash
# Cloner le dépôt
git clone https://github.com/sam-toafode/breast-cancer-classification.git
cd breast-cancer-classification

# Installer les dépendances
pip install -r requirements.txt

# Lancer le notebook
jupyter notebook Breast_Cancer_Classification.ipynb
```

---

## 🔬 Conclusion

Ce projet démontre qu'un modèle de **régression logistique**, bien préparé et optimisé, peut atteindre des performances élevées, robustes et interprétables pour la détection du cancer du sein. Il constitue une excellente base pour une **application d'aide au diagnostic**, avec des perspectives d'amélioration via l'ajustement du seuil de décision, l'intégration de nouveaux modèles, ou le déploiement sous forme d'API ou d'interface interactive.

---

## 👤 Auteur

**Sam TOAFODE**  
🌐 [sam-toafode.wuaze.com](https://sam-toafode.wuaze.com)

---

> ⚠️ *Ce projet est à vocation éducative. Il ne constitue pas un outil de diagnostic médical certifié.*