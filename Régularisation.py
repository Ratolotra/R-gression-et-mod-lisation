# app.py — Streamlit + pandas + modèles de comptage + régularisation (2025)
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import statsmodels.api as sm

st.set_page_config(page_title="Count Models + Regularization", layout="wide")
st.title("Régression de Comptage + Régularisation (Poisson, NB, Lasso, ElasticNet)")

# ====================== 1. Upload ======================
uploaded = st.file_uploader("Choisis ton CSV ou Excel", type=["csv", "xlsx"])

if uploaded:
    df = pd.read_csv(uploaded) if uploaded.name.endswith('.csv') else pd.read_excel(uploaded)
else:
    st.info("Pas de fichier → je charge un jeu de données simulées réalistes")
    np.random.seed(123)
    n = 3000
    df = pd.DataFrame({
        "age": np.random.normal(45, 15, n).clip(18, 90),
        "revenu": np.random.lognormal(11, 0.6, n),
        "sexe": np.random.choice([0, 1], n),
        "ville_grande": np.random.choice([0, 1], n, p=[0.6, 0.4]),
        "nb_accidents": np.random.negative_binomial(2, 0.3, n) + np.random.poisson(0.1, n) * 15
    })

st.success(f"Données chargées : {df.shape[0]} lignes × {df.shape[1]} colonnes")
st.dataframe(df.head(200), use_container_width=True)

# ====================== 2. Choix variables ======================
target = st.selectbox("Variable cible (comptage)", options=df.columns)
features = st.multiselect("Variables explicatives", options=[c for c in df.columns if c != target], 
                         default=[c for c in df.columns if c != target][:5])

if not features or target not in df.columns:
    st.stop()

X = df[features].copy()
y = df[target]

# Gestion catégorielles automatiques
cat_cols = X.select_dtypes(include=["object", "category"]).columns
if len(cat_cols) > 0:
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)

# ====================== 3. Modèle ======================
model_choice = st.radio("Modèle", 
    ["Poisson classique (statsmodels)", 
     "Poisson régularisé (Lasso / Ridge / ElasticNet)", 
     "Negative Binomial (statsmodels)"])

if st.button("Lancer l’analyse"):

    if "régularisé" in model_choice:
        # Standardisation obligatoire pour Lasso/Ridge
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        alpha = st.slider("Force régularisation (alpha)", 0.0001, 10.0, 0.01, step=0.01)
        l1_ratio = st.slider("Ratio L1 (1 = Lasso, 0 = Ridge)", 0.0, 1.0, 0.8)

        model = PoissonRegressor(alpha=alpha, l1_ratio=l1_ratio, max_iter=2000)
        model.fit(X_scaled, y)
        
        df["prediction"] = model.predict(X_scaled)
        
        st.success(f"Poisson régularisé → {np.sum(np.abs(model.coef_) > 1e-5)} variables conservées")
        coef_df = pd.DataFrame({"variable": X.columns, "coef": model.coef_})
        coef_df = coef_df.reindex(coef_df.coef.abs().sort_values(ascending=False).index)
        
        fig_coef = px.bar(coef_df.head(20), x="coef", y="variable", orientation="h",
                          title="Top 20 coefficients (après régularisation)")
        st.plotly_chart(fig_coef, use_container_width=True)

    else:
        X_const = sm.add_constant(X, has_constant="add")
        
        if "Negative Binomial" in model_choice:
            model = sm.GLM(y, X_const, family=sm.families.NegativeBinomial()).fit()
        else:
            model = sm.GLM(y, X_const, family=sm.families.Poisson()).fit()
            
        df["prediction"] = model.predict(X_const)
        st.write(model.summary())

    # ====================== 4. Résultats ======================
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Moyenne réelle", f"{y.mean():.3f}")
        st.metric("Moyenne prédite", f"{df['prediction'].mean():.3f}")
    with col2:
        deviance = -2 * (np.sum(y * np.log(y/model.mu + 1e-8) - (y - model.mu))) if "mu" in dir(model) else "N/A"
        st.metric("Déviance expliquée", f"{1 - model.deviance/model.null_deviance:.3f}" if hasattr(model, "null_deviance") else "via sklearn")

    # Graphique prédictions
    fig = px.scatter(df.sample(1000), x="prediction", y=target, 
                     color=np.log1p(df["prediction"]), marginal_x="histogram", marginal_y="histogram",
                     title="Prédictions vs Réel", trendline="ols")
    fig.add_trace(go.Line(x=[y.min(), y.max()], y=[y.min(), y.max()], 
                          line=dict(dash="dash", color="red"), name="y=x"))
    st.plotly_chart(fig, use_container_width=True)

    # Téléchargement
    result = df[[target, "prediction"] + features].copy()
    csv = result.to_csv(index=False).encode()
    st.download_button("Télécharger prédictions", csv, "predictions.csv", "text/csv")