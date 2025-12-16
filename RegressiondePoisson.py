# app.py
import streamlit as st
import pandas as pd
import plotly.express as px
import statsmodels.api as sm
import numpy as np



st.set_page_config(page_title="Analyse de données de comptage", layout="wide")

st.title("Régression Poisson & Negative Binomial")
st.sidebar.header("Chargement des données")

# 1. Upload du fichier
uploaded_file = st.sidebar.file_uploader(
    "Choisis ton fichier (csv, xlsx)", 
    type=["csv", "xlsx"]
)

if uploaded_file is not None:
    if uploaded_file.name.endswith('.csv'):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)
    
    st.success(f"Données chargées : {df.shape[0]} lignes, {df.shape[1]} colonnes")
    
    # Affichage brut
    st.subheader("Aperçu des données")
    st.dataframe(df.head(100), use_container_width=True)
    
    # 2. Choix des variables
    st.sidebar.subheader("Configuration du modèle")
    target = st.sidebar.selectbox("Variable à expliquer (comptage)", df.columns)
    
    # Exclure la cible des explicatives
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != target]
    
    covariates = st.sidebar.multiselect(
        "Variables explicatives", 
        options=numeric_cols,
        default=numeric_cols[:3] if len(numeric_cols) >= 3 else numeric_cols
    )
    
    if st.sidebar.button("Lancer l'analyse") and covariates:
        X = df[covariates]
        X = sm.add_constant(X)  # intercept
        y = df[target]
        
        # Vérification qu'il n'y a pas de valeurs négatives dans y
        if (y < 0).any():
            st.error("La variable cible contient des valeurs négatives → impossible avec Poisson/NB")
        else:
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Modèle Poisson")
                poisson_model = sm.GLM(y, X, family=sm.families.Poisson()).fit()
                st.success("Modèle convergé")
                st.write(poisson_model.summary())
                
                # Prédictions
                df['pred_poisson'] = poisson_model.predict(X)
                
            with col2:
                st.subheader("Modèle Negative Binomial")
                try:
                    nb_model = sm.GLM(y, X, family=sm.families.NegativeBinomial()).fit()
                    st.success("Modèle convergé")
                    st.write(nb_model.summary())
                    df['pred_nb'] = nb_model.predict(X)
                except:
                    st.error("NB n'a pas convergé (souvent normal si pas assez de dispersion)")
            
            # Comparaison visuelle
            st.subheader("Prédictions vs Réel")
            fig = px.scatter(df, x='pred_poisson', y=target, 
                           trendline="ols", title="Poisson")
            fig.add_scatter(x=df['pred_nb'], y=df[target], mode='markers', 
                          name='Negative Binomial')
            st.plotly_chart(fig, use_container_width=True)
            
            # Test de surdispersion simple
            mean_y = y.mean()
            var_y = y.var()
            dispersion_ratio = var_y / mean_y
            st.metric("Ratio Variance/Moyenne", f"{dispersion_ratio:.2f}", 
                     delta=f"{'Surdispersion' if dispersion_ratio>1.1 else 'Équidispersion'}")