# COINTEGRATION LAB 🌙 by THE MOON
# Streamlit App — анализ коинтеграции валютных и фондовых пар

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import yfinance as yf
from statsmodels.tsa.stattools import coint

# Настройки интерфейса
st.set_page_config(page_title="Cointegration Lab | THE MOON", layout="wide", page_icon="🌙")

# --- Стили ---
st.markdown("""
    <style>
    body {
        background-color: #0b0c10;
        color: #f0f0f0;
        font-family: 'Montserrat', sans-serif;
    }
    .stTextInput>div>div>input {
        background-color: #1c1f25;
        color: white;
        border: 1px solid #00e6e6;
    }
    .stButton>button {
        background-color: #00e6e6;
        color: black;
        font-weight: bold;
        border-radius: 5px;
        border: none;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #00b8b8;
        color: white;
    }
    </style>
""", unsafe_allow_html=True)

# --- Заголовок ---
st.title("🌙 COINTEGRATION LAB")
st.subheader("by THE MOON — анализ связи активов в реальном времени")
st.markdown("---")

# --- Ввод тикеров ---
col1, col2 = st.columns(2)
with col1:
    ticker1 = st.text_input("Введите первую пару", "EURUSD=X")
with col2:
    ticker2 = st.text_input("Введите вторую пару", "GBPUSD=X")

period = st.selectbox("Период данных", ["1y", "2y", "5y"], index=0)

# --- Кнопка запуска ---
if st.button("🔍 Запустить анализ"):
    try:
        # Загрузка данных
        data1 = yf.download(ticker1, period=period)["Close"]
        data2 = yf.download(ticker2, period=period)["Close"]
        df = pd.DataFrame({ticker1: data1, ticker2: data2}).dropna()

        # Тест коинтеграции
        score, pvalue, _ = coint(df[ticker1], df[ticker2])
        hedge_ratio = np.polyfit(df[ticker2], df[ticker1], 1)[0]
        spread = df[ticker1] - hedge_ratio * df[ticker2]

        # Расчёт half-life
        spread_lag = spread.shift(1).dropna()
        delta = spread.diff().dropna()
        beta = np.polyfit(spread_lag, delta.loc[spread_lag.index], 1)[0]
        halflife = -np.log(2) / beta if beta != 0 else np.nan

        # Вывод результатов
        st.markdown("### 📊 Результаты анализа:")
        st.write(f"**P-value:** {pvalue:.4f}")
        st.write(f"**Hedge Ratio (β):** {hedge_ratio:.4f}")
        st.write(f"**Half-Life:** {halflife:.2f} дней")

        if pvalue < 0.05:
            st.success("🟢 Пара коинтегрирована — есть устойчивая связь.")
        else:
            st.error("🔴 Коинтеграции не обнаружено.")

        # График спрэда
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=spread, name="Spread", line=dict(color="#00e6e6")))
        fig.update_layout(template="plotly_dark", title="Спрэд между активами", height=500)
        st.plotly_chart(fig, use_container_width=True)

    except Exception as e:
        st.error(f"Ошибка: {e}")
