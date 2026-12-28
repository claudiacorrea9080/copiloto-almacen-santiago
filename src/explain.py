import sqlite3
import joblib
import numpy as np
import pandas as pd
import shap

DB_PATH = "data/almacen.db"
MODEL_PATH = "models/xgb_demanda.joblib"

# Diccionario para traducir nombres técnicos a lenguaje de negocio
NOMBRES_AMIGABLES = {
    "temp_max_c": "temperatura máxima (calor/frío)",
    "es_fin_semana": "efecto fin de semana",
    "es_feriado": "día feriado",
    "es_quincena": "quincena (pago de sueldos)",
    "es_fin_mes": "fin de mes (pago de sueldos)",
    "dia_mes": "día del mes",
    "dia_semana": "día de la semana",
    "mes": "época del año (mes)",
    "lag_1": "venta de ayer",
    "lag_7": "venta de la semana pasada (mismo día)",
    "lag_14": "venta de hace 2 semanas",
    "ma_7": "tendencia promedio (últimos 7 días)",
    "id_producto": "popularidad base del producto",
    "categoria_cod": "tipo de producto (categoría)",
}


def cargar_contexto_explicacion():
    artifact = joblib.load(MODEL_PATH)
    modelo = artifact["modelo"]
    features = artifact["features"]
    cat_map_inv = {v: k for k, v in artifact["categoria_map"].items()}

    conn = sqlite3.connect(DB_PATH)
    productos = pd.read_sql("SELECT id_producto, nombre_producto, categoria FROM productos", conn)
    conn.close()

    explainer = shap.TreeExplainer(modelo)
    return modelo, explainer, features, cat_map_inv, productos


def explicar_prediccion(nombre_producto, X_fila_dict, top_n=3):
    """
    Recibe el nombre de un producto y un diccionario con los valores de sus variables
    para un día específico, y devuelve una explicación en lenguaje natural.
    """
    modelo, explainer, features, cat_map_inv, productos = cargar_contexto_explicacion()

    X_df = pd.DataFrame([X_fila_dict], columns=features)
    prediccion = max(0.0, float(modelo.predict(X_df)[0]))

    # Calcular valores SHAP (impacto de cada variable en unidades)
    shap_values = explainer.shap_values(X_df)[0]

    # Ordenar variables por mayor impacto absoluto (excluyendo id y categoría)
    impactos = []
    for feat, val_shap in zip(features, shap_values):
        if feat in ("id_producto", "categoria_cod"):
            continue
        impactos.append((feat, float(val_shap)))

    impactos.sort(key=lambda x: abs(x[1]), reverse=True)
    principales = impactos[:top_n]

    # Construir texto en español simple para la dueña del almacén
    frases = []
    for feat, impacto in principales:
        nombre_legible = NOMBRES_AMIGABLES.get(feat, feat)
        direccion = "sube" if impacto > 0 else "baja"
        frases.append(f"{nombre_legible} ({direccion} {abs(impacto):.1f} un.)")

    explicacion_texto = (
        f"Para **{nombre_producto}**, el modelo estima **{prediccion:.0f} unidades**. "
        f"Los factores que más influyeron fueron: " + ", ".join(frases) + "."
    )
    return explicacion_texto, principales


if __name__ == "__main__":
    # Ejemplo de prueba: Coca-Cola 1.5L en un sábado caluroso de quincena
    _, _, _, cat_map_inv, _ = cargar_contexto_explicacion()
    ejemplo = {
        "id_producto": 9,
        "categoria_cod": cat_map_inv.get("Bebidas", 0),
        "mes": 1,
        "dia_mes": 15,
        "dia_semana": 5,  # Sábado
        "es_fin_semana": 1,
        "es_feriado": 0,
        "es_quincena": 1,
        "es_fin_mes": 0,
        "temp_max_c": 32.0,
        "lag_1": 18.0,
        "lag_7": 26.0,
        "lag_14": 24.0,
        "ma_7": 20.5,
    }
    texto, _ = explicar_prediccion("Coca-Cola 1.5L", ejemplo)
    print("=== PRUEBA DE EXPLICABILIDAD (SHAP) ===")
    print(texto)