import sqlite3
import pandas as pd
import plotly.express as px
import streamlit as st
from src.agent import responder_pregunta
from src.inventory import generar_pronostico_14_dias

st.set_page_config(
    page_title="Copiloto Almacén Santiago",
    page_icon="🛒",
    layout="wide",
)

DB_PATH = "data/almacen.db"


@st.cache_data
def cargar_historico():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql(
        """
        SELECT v.fecha, c.mes, c.es_quincena, c.es_fin_mes, c.temp_max_c,
               p.nombre_producto, p.categoria,
               v.unidades_vendidas, v.ingreso_total, v.margen_bruto
        FROM ventas v
        JOIN calendario c ON v.fecha = c.fecha
        JOIN productos p ON v.id_producto = p.id_producto
        """,
        conn,
    )
    conn.close()
    df["fecha"] = pd.to_datetime(df["fecha"])
    return df


@st.cache_data
def cargar_predicciones():
    return generar_pronostico_14_dias()


# ---------------------------------------------------------
# ENCABEZADO
# ---------------------------------------------------------
st.title("🛒 Copiloto IA para Almacenes — Santiago")
st.markdown(
    "Predicción de demanda con **XGBoost**, alertas de quiebre de stock, "
    "explicabilidad con **SHAP** y asistente conversacional con **Gemini**."
)

df_hist = cargar_historico()
df_preds, df_resumen = cargar_predicciones()

# Navegación lateral (evita volver al inicio al usar el chat)
seccion = st.sidebar.radio(
    "Navegación",
    [
        "📊 Resumen del Negocio",
        "🚨 Alertas de Inventario (14 días)",
        "🤖 Chat Copiloto IA",
    ],
)

# ---------------------------------------------------------
# SECCIÓN 1: RESUMEN DEL NEGOCIO (BI)
# ---------------------------------------------------------
if seccion == "📊 Resumen del Negocio":
    venta_total = df_hist["ingreso_total"].sum()
    margen_total = df_hist["margen_bruto"].sum()
    criticos = int(df_resumen["estado"].str.contains("CRÍTICO").sum())

    c1, c2, c3 = st.columns(3)
    c1.metric("Venta Anual 2025 (CLP)", f"${venta_total:,.0f}".replace(",", "."))
    c2.metric("Margen Bruto Anual (CLP)", f"${margen_total:,.0f}".replace(",", "."))
    c3.metric("Productos en Riesgo Crítico", f"{criticos} productos")

    st.divider()

    col_izq, col_der = st.columns(2)
    with col_izq:
        st.subheader("Ventas por Categoría")
        cat_df = (
            df_hist.groupby("categoria", as_index=False)["ingreso_total"]
            .sum()
            .sort_values("ingreso_total", ascending=False)
        )
        fig_cat = px.bar(
            cat_df,
            x="categoria",
            y="ingreso_total",
            color="categoria",
            labels={"ingreso_total": "Ventas (CLP)", "categoria": "Categoría"},
        )
        st.plotly_chart(fig_cat, use_container_width=True)

    with col_der:
        st.subheader("Tendencia Mensual de Ventas")
        mes_df = df_hist.groupby("mes", as_index=False)["ingreso_total"].sum()
        fig_mes = px.line(
            mes_df,
            x="mes",
            y="ingreso_total",
            markers=True,
            labels={"ingreso_total": "Ventas (CLP)", "mes": "Mes"},
        )
        st.plotly_chart(fig_mes, use_container_width=True)

# ---------------------------------------------------------
# SECCIÓN 2: ALERTAS DE INVENTARIO (PREDICCIÓN)
# ---------------------------------------------------------
elif seccion == "🚨 Alertas de Inventario (14 días)":
    st.subheader("Proyección de Demanda y Punto de Reorden (Próximos 14 días)")
    filtro = st.selectbox(
        "Filtrar por estado:",
        ["Todos", "CRÍTICO - Pedir hoy", "ALERTA - Próximos días", "OK"],
    )

    tabla = df_resumen.copy()
    if filtro != "Todos":
        tabla = tabla[tabla["estado"] == filtro]

    cols_mostrar = [
        "nombre_producto",
        "categoria",
        "stock_actual",
        "demanda_14_dias",
        "fecha_quiebre",
        "pedido_sugerido",
        "estado",
    ]
    st.dataframe(tabla[cols_mostrar], use_container_width=True, hide_index=True)

# ---------------------------------------------------------
# SECCIÓN 3: CHAT COPILOTO IA
# ---------------------------------------------------------
elif seccion == "🤖 Chat Copiloto IA":
    st.subheader("Pregúntale a tu Copiloto")
    st.caption(
        "Ejemplos: *¿Qué productos están en estado crítico y cuánto pedir hoy?* · "
        "*¿Cuáles fueron los 3 productos que más margen dejaron en el año?*"
    )

    if "mensajes" not in st.session_state:
        st.session_state.mensajes = []

    for msg in st.session_state.mensajes:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    pregunta = st.chat_input("Escribe tu pregunta aquí...")
    if pregunta:
        st.session_state.mensajes.append({"role": "user", "content": pregunta})
        with st.chat_message("user"):
            st.markdown(pregunta)

        with st.chat_message("assistant"):
            with st.spinner("Consultando datos y modelo predictivo..."):
                respuesta = responder_pregunta(pregunta)
                st.markdown(respuesta)
        st.session_state.mensajes.append({"role": "assistant", "content": respuesta})