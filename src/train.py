import os
import sqlite3
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

DB_PATH = "data/almacen.db"
MODEL_PATH = "models/xgb_demanda.joblib"
os.makedirs("models", exist_ok=True)


def cargar_datos():
    conn = sqlite3.connect(DB_PATH)
    ventas = pd.read_sql("SELECT fecha, id_producto, unidades_vendidas FROM ventas", conn)
    calendario = pd.read_sql("SELECT * FROM calendario", conn)
    productos = pd.read_sql(
        "SELECT id_producto, nombre_producto, categoria, costo_unitario, precio_venta FROM productos",
        conn,
    )
    conn.close()
    return ventas, calendario, productos


def construir_dataset_ml(ventas, calendario, productos):
    # Matriz completa fecha x producto (para no perder días con 0 ventas)
    fechas = calendario["fecha"].unique()
    prods = productos["id_producto"].unique()
    idx = pd.MultiIndex.from_product([fechas, prods], names=["fecha", "id_producto"])
    df = pd.DataFrame(index=idx).reset_index()

    df = df.merge(ventas, on=["fecha", "id_producto"], how="left")
    df["unidades_vendidas"] = df["unidades_vendidas"].fillna(0)
    df = df.merge(calendario, on="fecha", how="left")
    df = df.merge(productos[["id_producto", "categoria"]], on="id_producto", how="left")

    df["fecha_dt"] = pd.to_datetime(df["fecha"])
    df = df.sort_values(["id_producto", "fecha_dt"]).reset_index(drop=True)

    # Feature Engineering: rezagos (lags) y promedio móvil por producto
    g = df.groupby("id_producto")["unidades_vendidas"]
    df["lag_1"] = g.shift(1)
    df["lag_7"] = g.shift(7)
    df["lag_14"] = g.shift(14)
    df["ma_7"] = g.transform(lambda s: s.shift(1).rolling(7).mean())

    # Codificación numérica de categoría para XGBoost
    df["categoria_cod"] = df["categoria"].astype("category").cat.codes

    # Eliminar primeras 14 filas por producto (no tienen lags completos)
    df = df.dropna(subset=["lag_14", "ma_7"]).reset_index(drop=True)
    return df


def entrenar():
    ventas, calendario, productos = cargar_datos()
    df = construir_dataset_ml(ventas, calendario, productos)

    features = [
        "id_producto",
        "categoria_cod",
        "mes",
        "dia_mes",
        "dia_semana",
        "es_fin_semana",
        "es_feriado",
        "es_quincena",
        "es_fin_mes",
        "temp_max_c",
        "lag_1",
        "lag_7",
        "lag_14",
        "ma_7",
    ]
    target = "unidades_vendidas"

    # Validación temporal estricta: 10 meses train / últimos 2 meses test
    fecha_corte = "2025-11-01"
    train = df[df["fecha"] < fecha_corte]
    test = df[df["fecha"] >= fecha_corte].copy()

    X_train, y_train = train[features], train[target]
    X_test, y_test = test[features], test[target]

    # 1. Baseline: promedio móvil últimos 7 días
    mae_baseline = mean_absolute_error(y_test, test["ma_7"])

    # 2. Modelo XGBoost
    modelo = XGBRegressor(
        n_estimators=250,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )
    modelo.fit(X_train, y_train)

    preds = np.clip(modelo.predict(X_test), 0, None)
    mae_xgb = mean_absolute_error(y_test, preds)
    mejora_pct = ((mae_baseline - mae_xgb) / mae_baseline) * 100

    print("=== EVALUACIÓN TEMPORAL (Nov - Dic 2025) ===")
    print(f"MAE Baseline (media 7 días): {mae_baseline:.2f} unidades/día")
    print(f"MAE XGBoost:                 {mae_xgb:.2f} unidades/día")
    print(f"Mejora frente al baseline:   {mejora_pct:.1f}%")

    # Guardar modelo + metadatos
    artifact = {
        "modelo": modelo,
        "features": features,
        "categoria_map": dict(
            enumerate(df["categoria"].astype("category").cat.categories)
        ),
        "mae_baseline": mae_baseline,
        "mae_xgb": mae_xgb,
    }
    joblib.dump(artifact, MODEL_PATH)
    print(f"\nModelo guardado con éxito en: {MODEL_PATH}")


if __name__ == "__main__":
    entrenar()