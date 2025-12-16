# app.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve
)
import plotly.graph_objects as go
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt

st.set_page_config(page_title="Régression Logistique Binaire", layout="wide")

st.title("🔍 Régression Logistique - Classification Binaire")
st.markdown("""
Application interactive avec **upload CSV**, entraînement automatique, 
visualisation des résultats et prédiction sur de nouvelles données.
""")

# Sidebar
st.sidebar.header("1. Charger les données")
uploaded_file = st.sidebar.file_uploader("Choisissez un fichier CSV", type=["csv"])

# Exemple de dataset intégré (Heart Failure)
if uploaded_file is None:
    st.sidebar.info("Pas de fichier ? Utilise le dataset exemple (Heart Failure)")
    if st.sidebar.button("Charger dataset exemple"):
        df = pd.read_csv("data/heart_failure.csv")
        st.session_state.df = df
else:
    try:
        df = pd.read_csv(uploaded_file)
        st.session_state.df = df
    except:
        st.error("Erreur de lecture du fichier. Vérifiez le format CSV.")
        st.stop()

if 'df' not in st.session_state:
    st.info("Charge un fichier ou clique sur le bouton exemple pour commencer.")
    st.stop()

df = st.session_state.df
st.write("### Aperçu des données", df.head())

# 2. Sélection de la cible
st.sidebar.header("2. Paramètres")
target_col = st.sidebar.selectbox("Colonne cible (binaire 0/1)", df.columns)
if df[target_col].nunique() != 2:
    st.error(f"La colonne {target_col} doit être binaire (2 valeurs uniques).")
    st.stop()

# Features
feature_cols = st.sidebar.multiselect(
    "Variables explicatives", 
    options=[c for c in df.columns if c != target_col],
    default=[c for c in df.columns if c != target_col][:10]
)

if len(feature_cols) == 0:
    st.warning("Sélectionne au moins une variable explicative.")
    st.stop()

X = df[feature_cols]
y = df[target_col]

# Affichage balance des classes
st.write("### Distribution de la cible")
fig = px.pie(values=y.value_counts().values, names=y.value_counts().index, 
             title="Répartition des classes")
st.plotly_chart(fig, use_container_width=True)

# 3. Paramètres du modèle
st.sidebar.header("3. Hyperparamètres")
C_value = st.sidebar.slider("Inverse de la force de régularisation (C)", 0.01, 10.0, 1.0)
penalty = st.sidebar.selectbox("Type de régularisation", ["l2", "l1", "elasticnet", "none"])
solver = st.sidebar.selectbox("Solver", ["lbfgs", "liblinear", "saga"], index=2)
class_weight = st.sidebar.checkbox("Pondération automatique (classes déséquilibrées)", value=True)

# Train / Test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Standardisation (fortement recommandée)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Entraînement
@st.cache_resource
def train_model():
    model = LogisticRegression(
        C=C_value,
        penalty=penalty if penalty != "none" else None,
        solver=solver,
        class_weight='balanced' if class_weight else None,
        max_iter=1000,
        random_state=42
    )
    model.fit(X_train_scaled, y_train)
    return model, scaler

model, scaler = train_model()

# Prédictions
y_pred = model.predict(X_test_scaled)
y_proba = model.predict_proba(X_test_scaled)[:, 1]

# Métriques
acc = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_proba)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

st.write("## 📊 Résultats du modèle")
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Accuracy", f"{acc:.3f}")
col2.metric("AUC-ROC", f"{auc:.3f}")
col3.metric("Precision", f"{prec:.3f}")
col4.metric("Recall", f"{rec:.3f}")
col5.metric("F1-Score", f"{f1:.3f}")

# Matrice de confusion
st.write("### Matrice de confusion")
cm = confusion_matrix(y_test, y_pred)
fig_cm = px.imshow(cm, text_auto=True, aspect="auto",
                   labels=dict(x="Prédit", y="Réel"),
                   x=['0', '1'], y=['0', '1'])
st.plotly_chart(fig_cm, use_container_width=True)

# Courbe ROC
fpr, tpr, _ = roc_curve(y_test, y_proba)
fig_roc = go.Figure()
fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f'AUC = {auc:.3f}'))
fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines', line=dict(dash='dash')))
fig_roc.update_layout(title="Courbe ROC", xaxis_title="Taux faux positifs", yaxis_title="Taux vrais positifs")
st.plotly_chart(fig_roc, use_container_width=True)

# Coefficients
st.write("### Coefficients du modèle")
coef_df = pd.DataFrame({
    "Variable": feature_cols,
    "Coefficient": model.coef_[0],
    "Odds Ratio (exp(coef))": np.exp(model.coef_[0])
}).sort_values(by="Coefficient", key=abs, ascending=False)

st.dataframe(coef_df.style.format({"Coefficient": "{:.4f}", "Odds Ratio (exp(coef))": "{:.3f}"}))

# 4. Prédiction sur nouvelles données
st.sidebar.header("4. Prédiction individuelle")
st.write("## 🔮 Prédire sur une nouvelle observation")
input_data = {}
for col in feature_cols:
    val = st.number_input(f"{col}", value=float(X[col].mean()), step=0.01, format="%.4f")
    input_data[col] = val

if st.button("Prédire"):
    input_df = pd.DataFrame([input_data])
    input_scaled = scaler.transform(input_df)
    proba = model.predict_proba(input_scaled)[0][1]
    pred = model.predict(input_scaled)[0]
    
    st.success(f"**Prédiction : Classe {pred}**")
    st.metric("Probabilité classe 1", f"{proba:.3f}")
    st.progress(proba)

# Téléchargement du modèle (optionnel)
st.sidebar.download_button(
    label="Télécharger le modèle (pickle)",
    data=pd.Series([model, scaler]).to_pickle("model_logistic.pkl"),
    file_name="regression_logistique.pkl",
    mime="application/octet-stream"
)