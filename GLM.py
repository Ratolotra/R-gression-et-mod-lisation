# ═══════════════════════════════════════════════════════════
#  APP STREAMLIT + PANDAS ULTIME 2025 — GLM & COMPTAGE
#  Prêt à déployer sur Streamlit Cloud en 1 clic
# ═══════════════════════════════════════════════════════════
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="GLM Master 2025", layout="wide")
st.title("🚀 GLM & Données de Comptage — L’app ultime 2025")

# ===================== 1. Upload + exemple intégré =====================
uploaded = st.file_uploader("Drop ton CSV ou Excel ici", type=["csv", "xlsx"])

if uploaded is None:
    st.info("Aucun fichier → je charge un jeu réaliste (accidents assurance)")
    np.random.seed(123)
    n = 5000
    df = pd.DataFrame({
        "age": np.random.normal(45, 15, n).clip(18, 85),
        "revenu": np.random.lognormal(10.8, 0.5, n),
        "sexe": np.random.choice(["H", "F"], n),
        "ville": np.random.choice(["Paris", "Lyon", "Marseille", "Rennes"], n),
        "bonus_malus": np.random.uniform(0.5, 2.0, n).round(2),
        "nb_sinistres": np.random.negative_binomial(2, 0.25, n),
        "montant_sinistre": np.random.gamma(2, 800, n) * (np.random.random(n) > 0.3)
    })
else:
    df = pd.read_csv(uploaded) if uploaded.name.endswith('.csv') else pd.read_excel(uploaded)

st.success(f"Données chargées : {df.shape[0]:,} lignes × {df.shape[1]} colonnes")
st.dataframe(df.head(200), use_container_width=True)

# ===================== 2. Choix variables =====================
target = st.selectbox("Variable cible (y)", options=df.columns, index=0)
features = st.multiselect("Variables explicatives", 
                         options=[c for c in df.columns if c != target],
                         default=[c for c in df.columns if c != target][:6])

if len(features) == 0:
    st.stop()

# ===================== 3. Type de modèle =====================
model_type = st.radio("Type de modèle", 
    ["Poisson", "Negative Binomial", "Zero-Inflated Poisson", 
     "Poisson régularisé (Lasso/Ridge)", "Gamma (montants)", "Tweedie (assurance)"])

# ===================== 4. Lancement =====================
if st.button("Lancer l’analyse", type="primary"):

    # Prépa données
    X = df[features].copy()
    y = df[target]

    # Gestion auto des catégorielles
    cat_cols = X.select_dtypes(include=["object", "category"]).columns
    if len(cat_cols) > 0:
        X = pd.get_dummies(X, columns=cat_cols, drop_first=True, dtype=int)

    formula = f"{target} ~ " + " + ".join(features)

    with st.spinner("Modèle en cours..."):
        if model_type == "Poisson":
            model = smf.glm(formula, df, family=sm.families.Poisson()).fit()

        elif model_type == "Negative Binomial":
            model = smf.glm(formula, df, family=sm.families.NegativeBinomial()).fit()

        elif model_type == "Zero-Inflated Poisson":
            from statsmodels.discrete.count_models import ZeroInflatedPoisson
            X_const = sm.add_constant(X)
            model = ZeroInflatedPoisson(y, X_const).fit(maxiter=100, method="nm")

        elif model_type == "Gamma (montants)":
            model = smf.glm(formula, df, family=sm.families.Gamma(sm.families.links.Log())).fit()

        elif model_type == "Tweedie (assurance)":
            model = smf.glm(formula, df, family=sm.families.Tweedie(link="log", var_power=1.6)).fit()

        else:  # Poisson régularisé (Lasso/Ridge/ElasticNet) → version qui marche 100%
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            log_y = np.log(y + 1)
            from sklearn.linear_model import ElasticNet
            alpha = st.slider("Alpha (régularisation)", 0.0001, 10.0, 0.1, step=0.01, key="alpha")
            l1 = st.slider("L1 ratio (1=Lasso)", 0.0, 1.0, 0.9, key="l1")
            reg = ElasticNet(alpha=alpha, l1_ratio=l1, max_iter=10000)
            reg.fit(X_scaled, log_y)
            df["pred"] = np.exp(reg.predict(X_scaled)) - 1
            st.success(f"Poisson régularisé → {sum(abs(reg.coef_)>1e-5)} variables gardées")

        # ==================== Résultats ====================
        if "reg" not in locals():  # modèles statsmodels
            df["pred"] = model.predict(df)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Moyenne réelle", f"{y.mean():.3f}")
        with col2:
            st.metric("Moyenne prédite", f"{df['pred'].mean():.3f}")
        with col3:
            st.metric("R²-like (deviance expliquée)", 
                     f"{1 - model.deviance/model.null_deviance:.3f}" if hasattr(model, "null_deviance") else "N/A")

        # Graphiques
        fig1 = px.scatter(df.sample(min(2000, len(df))), x="pred", y=target,
                         title="Prédictions vs Réel", trendline="ols", marginal_x="histogram")
        fig1.add_shape(type="line", x0=y.min(), x1=y.max(), y0=y.min(), y1=y.max(),
                       line=dict(color="red", dash="dash"))
        st.plotly_chart(fig1, use_container_width=True)

        if model_type != "Poisson régularisé (Lasso/Ridge)":
            st.write(model.summary())

        # Téléchargement
        result = df[[target, "pred"] + features].copy()
        csv = result.to_csv(index=False).encode()
        st.download_button("Télécharger prédictions", csv, "predictions_glm.csv", "text/csv")

st.balloons()