# 👥 Création de personas par clustering

Application Streamlit qui segmente des clients avec **K-means** et génère des fiches personas
(profils, radar, projection ACP, export CSV).

## Fonctionnalités

- Import d'un fichier CSV (détection automatique du séparateur)
- Choix du nombre de personas avec la méthode du coude et le score de silhouette
- Visualisation des clusters (ACP 2D) et de leur répartition
- Profils par persona : moyennes, graphique radar, écarts à la moyenne
- Fiches personas avec nom éditable et export CSV

## Structure du projet

```
persona-clustering/
├── app.py                 # Application Streamlit
├── requirements.txt       # Dépendances
├── README.md
├── LICENSE
├── .gitignore
├── .streamlit/
│   └── config.toml        # Configuration Streamlit
├── data/
│   ├── README.md          # Instructions pour récupérer le dataset
│   └── .gitkeep
└── docs/
    └── README.md          # Captures d'écran
```

## Installation

```bash
git clone https://github.com/<votre-compte>/persona-clustering.git
cd persona-clustering
python -m venv .venv
source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Données

Dataset conseillé : **Customer Personality Analysis** sur Kaggle.
Voir `data/README.md` pour les instructions.

## Méthode

1. Préparation : nettoyage, variables dérivées (`Age`, `Depenses`, `Enfants`), standardisation
2. Clustering : K-means, k choisi via coude + silhouette
3. Interprétation : profils par cluster, écarts à la moyenne
4. Rédaction : fiches personas nommées par l'utilisateur

## Déploiement

Streamlit Community Cloud : connecter le dépôt GitHub, choisir `app.py` comme fichier principal.

## Licence

MIT
