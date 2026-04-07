import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
import plotly.express as px

# Configuração da página
st.set_page_config(page_title="IA de Preço de Carros", layout="wide")

st.title("🚗 IA de Previsão de Preço de Carros")

# Carregar dados
df = pd.read_csv('carros.csv')

# Treinar modelo
X = df[['ano', 'km']]
y = df['preço']

modelo = LinearRegression()
modelo.fit(X, y)

# Sidebar (menu lateral)
st.sidebar.header("📊 Simulação")

ano = st.sidebar.slider("Ano do carro", 2010, 2025, 2019)
km = st.sidebar.slider("Quilometragem", 0, 200000, 50000)

# Previsão
novo = pd.DataFrame([[ano, km]], columns=['ano', 'km'])
preço_previsto = modelo.predict(novo)[0]

st.subheader("💰 Preço estimado:")
st.success(f"R$ {preço_previsto:,.2f}")

# Criar coluna de previsão
df['preço_previsto'] = modelo.predict(X)

# Layout em colunas
col1, col2 = st.columns(2)

df['km_invertido'] = df['km'].max() - df['km']

X = df[['ano', 'km_invertido']]

df['km'] = df['km'] / 1000

with col1:
    st.subheader("📈 Dados reais")
    fig1 = px.scatter(
        df,
        x='ano',
        y='preço',
        size='km_invertido',
        color='preço',
        hover_data=['km'],
        title='Preços reais'
    )
    fig1.update_layout(
        template='plotly_dark',
        paper_bgcolor='black',
        plot_bgcolor='black',
    )
    st.plotly_chart(fig1, use_container_width=True)

    st.markdown("""
    <style>
    .stPlotlyChart {
        background-color: white;
        padding: 10px;
        border-radius: 10px;
        box-shadow: 0px 4px 12px rgba(0,0,0,0.4);
    }
    </style>
""", unsafe_allow_html=True)

with col2:
    st.subheader("🧠 Tendência da IA")
    fig2 = px.line(
        df,
        x='ano',
        y='preço_previsto',
        title='Previsão da IA'
    )
    fig2.update_layout(
        template='plotly_dark',
        paper_bgcolor='black',
        plot_bgcolor='black',
        )
    st.plotly_chart(fig2, use_container_width=True)

    st.markdown("""
    <style>
    .stPlotlyChart {
        background-color: black;
        padding: 10px;
        border-radius: 10px;
        box-shadow: 0px 4px 12px rgba(0,0,0,0.4);
    }
    </style>
""", unsafe_allow_html=True)

# Insights automáticos
st.subheader("📊 Insights")

if df['preço'].iloc[-1] > df['preço'].iloc[0]:
    st.info("📈 Os preços aumentam com o tempo (carros mais novos são mais caros).")

if km > 100000:
    st.warning("⚠️ Alta quilometragem tende a reduzir o preço.")
