import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Création de personas", page_icon="👥", layout="wide")
st.title("👥 Création de personas par clustering")
st.caption("Dataset conseillé : Customer Personality Analysis (Kaggle, fichier marketing_campaign.csv)")


# ---------- Chargement ----------
@st.cache_data
def charger(fichier):
    # sep=None : détection automatique (le fichier Kaggle est séparé par des tabulations)
    return pd.read_csv(fichier, sep=None, engine="python")


@st.cache_data
def preparer(df, annee_ref):
    df = df.copy()
    if "Year_Birth" in df:
        df["Age"] = annee_ref - df["Year_Birth"]
    cols_dep = [c for c in df.columns if c.startswith("Mnt")]
    if cols_dep:
        df["Depenses"] = df[cols_dep].sum(axis=1)
    if {"Kidhome", "Teenhome"} <= set(df.columns):
        df["Enfants"] = df["Kidhome"] + df["Teenhome"]
    if "Income" in df:
        df = df.dropna(subset=["Income"])
        df = df[df["Income"] < df["Income"].quantile(0.995)]
    if "Age" in df:
        df = df[df["Age"] < 100]
    return df.reset_index(drop=True)


fichier = st.sidebar.file_uploader("Fichier CSV", type=["csv", "tsv", "txt"])
if fichier is None:
    st.info("Importez le fichier CSV dans la barre latérale pour commencer.")
    st.stop()

brut = charger(fichier)
annee_ref = st.sidebar.number_input("Année de référence (calcul de l'âge)", 2000, 2100, 2024)
df = preparer(brut, annee_ref)

# ---------- Paramètres ----------
st.sidebar.header("Paramètres")
numeriques = df.select_dtypes("number").columns.tolist()
defaut = [c for c in ["Age", "Income", "Depenses", "Enfants", "Recency",
                      "NumWebPurchases", "NumStorePurchases", "NumWebVisitsMonth"]
          if c in numeriques]
variables = st.sidebar.multiselect("Variables de segmentation", numeriques, default=defaut)
k = st.sidebar.slider("Nombre de personas (k)", 2, 8, 4)

if len(variables) < 2:
    st.warning("Sélectionnez au moins deux variables.")
    st.stop()

X = StandardScaler().fit_transform(df[variables])
Xs = pd.DataFrame(X, columns=variables)


# ---------- Choix de k ----------
@st.cache_data
def evaluer_k(X, kmax=8):
    res = []
    for n in range(2, kmax + 1):
        km = KMeans(n_clusters=n, n_init=10, random_state=42).fit(X)
        res.append({"k": n, "Inertie": km.inertia_,
                    "Silhouette": silhouette_score(X, km.labels_)})
    return pd.DataFrame(res)


# ---------- Modèle final ----------
km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
df["cluster"] = km.labels_
Xs["cluster"] = km.labels_

tab1, tab2, tab3, tab4 = st.tabs(
    ["1. Choix de k", "2. Visualisation", "3. Profils", "4. Fiches personas"]
)

# ---------- Onglet 1 ----------
with tab1:
    st.subheader("Méthode du coude et score de silhouette")
    scores = evaluer_k(X)
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.line(scores, x="k", y="Inertie", markers=True,
                            title="Méthode du coude"), use_container_width=True)
    c2.plotly_chart(px.line(scores, x="k", y="Silhouette", markers=True,
                            title="Score de silhouette (plus haut = mieux)"),
                    use_container_width=True)
    meilleur = int(scores.loc[scores["Silhouette"].idxmax(), "k"])
    st.write(f"Meilleur score de silhouette : **k = {meilleur}**. "
             f"Valeur actuelle (k = {k}) : "
             f"**{silhouette_score(X, km.labels_):.3f}**. "
             "Au-delà de 4 à 6 personas, ils deviennent difficiles à exploiter.")

# ---------- Onglet 2 ----------
with tab2:
    st.subheader("Projection ACP en 2D")
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)
    dfp = pd.DataFrame(coords, columns=["PC1", "PC2"])
    dfp["Persona"] = df["cluster"].astype(str)
    st.plotly_chart(px.scatter(dfp, x="PC1", y="PC2", color="Persona", opacity=0.7),
                    use_container_width=True)
    st.caption(f"Variance expliquée : {pca.explained_variance_ratio_.sum():.0%}")

    st.subheader("Répartition")
    rep = df["cluster"].value_counts(normalize=True).sort_index().reset_index()
    rep.columns = ["Persona", "Part"]
    rep["Persona"] = rep["Persona"].astype(str)
    st.plotly_chart(px.pie(rep, names="Persona", values="Part", hole=0.4),
                    use_container_width=True)

# ---------- Onglet 3 ----------
with tab3:
    st.subheader("Moyennes par persona")
    profil = df.groupby("cluster")[variables].mean().round(1)
    profil.insert(0, "Part (%)", (df["cluster"].value_counts(normalize=True)
                                  .sort_index() * 100).round(1))
    st.dataframe(profil, use_container_width=True)

    st.subheader("Radar (valeurs normalisées entre clusters)")
    moy = df.groupby("cluster")[variables].mean()
    norm = (moy - moy.min()) / (moy.max() - moy.min()).replace(0, 1)
    fig = go.Figure()
    for c in norm.index:
        fig.add_trace(go.Scatterpolar(
            r=norm.loc[c].tolist() + [norm.loc[c].iloc[0]],
            theta=variables + [variables[0]], fill="toself", name=f"Persona {c}"))
    fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])))
    st.plotly_chart(fig, use_container_width=True)

# ---------- Onglet 4 ----------
with tab4:
    st.subheader("Fiches personas")
    st.caption("Nommez chaque persona selon ce qui le distingue des autres.")
    ecarts = Xs.groupby("cluster")[variables].mean()  # écart à la moyenne globale (z-score)

    for c in sorted(df["cluster"].unique()):
        part = (df["cluster"] == c).mean()
        with st.container(border=True):
            col_a, col_b = st.columns([1, 2])
            with col_a:
                nom = st.text_input("Nom du persona", f"Persona {c}", key=f"nom_{c}")
                st.metric("Poids dans la base", f"{part:.0%}")
                st.write(f"**{(df['cluster'] == c).sum()}** individus")
            with col_b:
                e = ecarts.loc[c].sort_values(ascending=False)
                st.markdown(f"**{nom} : ce qui le distingue**")
                st.markdown("Plus élevé que la moyenne :")
                for v, z in e.head(3).items():
                    if z > 0:
                        st.markdown(f"- {v} : {df[df.cluster == c][v].mean():.1f} "
                                    f"(écart {z:+.2f} σ)")
                st.markdown("Plus faible que la moyenne :")
                for v, z in e.tail(3).iloc[::-1].items():
                    if z < 0:
                        st.markdown(f"- {v} : {df[df.cluster == c][v].mean():.1f} "
                                    f"(écart {z:+.2f} σ)")

    st.download_button("Télécharger les données avec persona (CSV)",
                       df.to_csv(index=False).encode("utf-8"),
                       "clients_personas.csv", "text/csv")
