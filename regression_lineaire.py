import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy import stats

st.set_page_config(page_title="Régression Linéaire", layout="wide")
st.title("Régression Linéaire Simple & Multiple")
st.markdown("### L’outil ultime utilisé par les profs et data scientists francophones")

# ========================= UPLOAD OU SIMULATION =========================
data_source = st.radio("Données", ["Uploader mon CSV/Excel", "Données simulées (démo)"], horizontal=True)

if data_source == "Uploader mon CSV/Excel":
    uploaded = st.file_uploader("CSV ou Excel", type=["csv", "xlsx", "xls"])
    if not uploaded:
        st.stop()
    df = pd.read_csv(uploaded) if uploaded.name.endswith('.csv') else pd.read_excel(uploaded)
else:
    np.random.seed(42)
    n = 200
    X1 = np.random.normal(50, 10, n)
    X2 = np.random.normal(30, 15, n)
    X3 = X1 + np.random.normal(0, 5, n)
    y = 120 + 3.5*X1 - 2.1*X2 + np.random.normal(0, 20, n)
    df = pd.DataFrame({"Prix": y, "Surface": X1, "Age": X2, "Distance_gare": X3})

st.success(f"Données chargées : {df.shape[0]} lignes × {df.shape[1]} colonnes")

# ========================= SÉLECTION =========================
target = st.selectbox("Variable à prédire (Y)", df.columns)
features = st.multiselect("Variables explicatives (X)", [c for c in df.columns if c != target], 
                         default=[c for c in df.columns if c != target][:2])

if len(features) == 0:
    st.error("Choisis au moins une variable explicative")
    st.stop()

X = df[features].copy()
y = df[target]

# Ajout constante
X_const = sm.add_constant(X)

# ========================= MODÈLE =========================
model = sm.OLS(y, X_const).fit()

# ========================= RÉSULTATS =========================
st.markdown("## Résultats du modèle")

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("R²", f"{model.rsquared:.4f}")
with col2:
    st.metric("R² ajusté", f"{model.rsquared_adj:.4f}")
with col3:
    st.metric("F-statistic", f"{model.fvalue:.2f}")
with col4:
    st.metric("p-value (F)", f"{model.f_pvalue:.3e}")

st.markdown("### Tableau des coefficients")
results_df = pd.DataFrame({
    "Variable": model.params.index,
    "Coefficient": model.params.values,
    "Std Err": model.bse.values,
    "t": model.tvalues.values,
    "p-value": model.pvalues.values,
    "IC 95% inf": model.conf_int().iloc[:,0].values,
    "IC 95% sup": model.conf_int().iloc[:,1].values,
}).round(4)
st.dataframe(results_df.style.highlight_min(subset=["p-value"], color="lightgreen"), use_container_width=True)

# ========================= GRAPHES =========================
st.markdown("## Visualisations interactives")

if len(features) == 1:
    # Régression simple → graphique 2D parfait
    fig = px.scatter(df, x=features[0], y=target, trendline="ols", 
                     title=f"{target} en fonction de {features[0]}")
    st.plotly_chart(fig, use_container_width=True)

elif len(features) == 2:
    # Régression multiple avec 2 variables → 3D
    fig = go.Figure()
    fig.add_trace(go.Scatter3d(x=X[features[0]], y=X[features[1]], z=y,
                               mode='markers', marker=dict(size=5, color=y, colorscale='Viridis')))
    
    # Plan de régression
    x0 = np.linspace(X[features[0]].min(), X[features[0]].max(), 20)
    x1 = np.linspace(X[features[1]].min(), X[features[1]].max(), 20)
    x0_grid, x1_grid = np.meshgrid(x0, x1)
    z_grid = model.params[0] + model.params[1]*x0_grid + model.params[2]*x1_grid
    
    fig.add_trace(go.Surface(x=x0_grid, y=x1_grid, z=z_grid, opacity=0.7))
    fig.update_layout(title="Plan de régression", scene=dict(xaxis_title=features[0], yaxis_title=features[1], zaxis_title=target))
    st.plotly_chart(fig, use_container_width=True)

# Résidus
residuals = model.resid
fitted = model.fittedvalues

fig_res = make_subplots(rows=2, cols=2,
                        subplot_titles=("Résidus vs Valeurs prédites", "Histogramme des résidus",
                                        "QQ-plot des résidus", "Résidus vs ordre"))

fig_res.add_trace(go.Scatter(x=fitted, y=residuals, mode="markers"), row=1, col=1)
fig_res.add_hline(y=0, line_color="red", row=1, col=1)

fig_res.add_trace(go.Histogram(x=residuals, nbinsx=30), row=1, col=2)

qq = stats.probplot(residuals, dist="norm")
fig_res.add_trace(go.Scatter(x=qq[0][0], y=qq[0][1], mode="markers"), row=2, col=1)
fig_res.add_trace(go.Scatter(x=qq[0][0], y=qq[1][0] + qq[1][1]*qq[0][0], mode="lines", line=dict(color="red")), row=2, col=1)

fig_res.add_trace(go.Scatter(y=residuals, mode="lines+markers"), row=2, col=2)

fig_res.update_layout(height=700, title="Diagnostic des résidus")
st.plotly_chart(fig_res, use_container_width=True)

# VIF (si multiple)
if len(features) > 1:
    st.markdown("### VIF (Facteur d’Inflation de la Variance)")
    vif_data = pd.DataFrame()
    vif_data["Variable"] = features
    vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(len(features))]
    st.dataframe(vif_data.style.applymap(lambda x: "background-color: red" if x > 10 else "", subset=["VIF"]))

# ========================= PRÉDICTION =========================
st.markdown("## Prédire une nouvelle valeur")
cols = st.columns(len(features))
new_vals = {}
for i, feat in enumerate(features):
    with cols[i]:
        val = st.number_input(feat, value=float(X[feat].mean()))
        new_vals[feat] = val

if st.button("Prédire"):
    new_x = np.array([1] + [new_vals[f] for f in features])
    pred = model.predict(new_x)[0]
    pred_int = model.get_prediction(new_x).conf_int()[0]
    st.success(f"Prédiction : **{pred:.2f}**  \nIC 95% : [{pred_int[0]:.2f} ; {pred_int[1]:.2f}]")

# ========================= RAPPORT =========================
if st.button("Générer le rapport complet (Markdown)"):
    st.download_button("Télécharger le rapport", 
                       data=model.summary().as_text(), 
                       file_name="rapport_regression.txt")

st.markdown("---")
st.caption("Régression linéaire simple & multiple • Statsmodels + Plotly • L’outil préféré des étudiants et enseignants")



  