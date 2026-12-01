# 🏠 Prédiction Prix Maison — Régression Linéaire
> 50 000 maisons • 18 features • R² = 0.78 • MAE ≈ 205 000 • 100% CPU

##  Structure
```
house_price_v2/
├── data/
│   └── house_price_50k.csv    ← Dataset (50 000 maisons)
├── models/                    ← Pipeline sauvegardé
├── resultats/                 ← Graphiques d'analyse
├── train.py                   ← Entraînement + évaluation
├── app.py                     ← Interface web Gradio
└── requirements.txt
```

## Lancement (3 commandes)
```bash
pip install -r requirements.txt
python train.py      # ~30 secondes sur CPU
python app.py        # Ouvre http://localhost:7860
```

## Performances (jeu de test)
| Métrique | Valeur |
|---|---|
| R² | 0.783 |
| MAE | ≈ 205 000 |
| RMSE | à compléter |
| Cross-val (5-fold) | à compléter |

![Analyse du modèle](resultats/analyse_modele.png)

## Pipeline complet
```
Données brutes (18 features)
    ↓ StandardScaler        → colonnes numériques
    ↓ OneHotEncoder         → location (premium/medium/low)
    ↓ OrdinalEncoder        → income_level (low < mid < high)
    ↓ Ridge Regression
    → Prix estimé
```

##  Features utilisées
| Feature | Type | Description |
|---|---|---|
| area | Numérique | Surface en m² (variable dominante) |
| bedrooms / bathrooms / floors | Numérique | Nombre de pièces |
| age | Numérique | Âge de la maison |
| distance | Numérique | Distance du centre (km) |
| crime_rate | Numérique | Taux de criminalité |
| population_density | Numérique | Densité habitants/km² |
| garage / parking / garden ... | Binaire (0/1) | Équipements |
| location | Catégoriel | premium / medium / low |
| income_level | Ordinal | low < mid < high |

## ⚠️ Limites et améliorations
- Le modèle linéaire sous-estime les prix élevés (> 2 M), visible sur le graphique Réel vs Prédit.
- Pistes : transformation `log(price)`, modèles à arbres (Random Forest, Gradient Boosting), interactions entre variables (ex. `area × location`).
