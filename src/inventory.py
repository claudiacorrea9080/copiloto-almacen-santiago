import sqlite3
from datetime import datetime, timedelta
import joblib
import numpy as np
import pandas as pd

DB_PATH = "data/almacen.db"
MODEL_PATH = "models/xgb_demanda.joblib"


def generar_pronostico_14_dias():
    artifact = joblib.load(MODEL_PATH)
    modelo = artifact["modelo"]
    features = artifact["features"]
    cat_map_inv = {v: k for k, v in artifact["categoria_map"].items()}

    conn = sqlite3.connect(DB_PATH)
    ventas = pd.read_sql("SELECT fecha, id_producto, unidades_vendidas FROM ventas", conn)
    productos = pd.read_sql("""
        SELECT p.*, pr.lead_time_dias, pr.nombre_proveedor
        FROM productos p
        JOIN proveedores pr ON p.id_proveedor = pr.id_proveedor
    """, conn)
    inventario = pd.read_sql("SELECT id_producto, stock_actual FROM inventario", conn)
    conn.close()

    # Últimos 14 días reales de historia para calcular lags iniciales
    ultima_fecha = pd.to_datetime(ventas["fecha"].max())
    fechas_hist = pd.date_range(ultima_fecha - timedelta(days=20), ultima_fecha)

    hist_rows = []
    for _, prod in productos.iterrows():
        pid = prod["id_producto"]
        v_prod = ventas[ventas["id_producto"] == pid].set_index("fecha")["unidades_vendidas"]
        for f in fechas_hist:
            f_str = f.strftime("%Y-%m-%d")
            hist_rows.append({
                "fecha": f_str,
                "id_producto": pid,
                "unidades_vendidas": float(v_prod.get(f_str, 0.0)),
            })
    historia = pd.DataFrame(hist_rows)

    # Predecir de forma recursiva los próximos 14 días (Enero 2026)
    pred_rows = []
    for i in range(1, 15):
        f_pred = ultima_fecha + timedelta(days=i)
        f_str = f_pred.strftime("%Y-%m-%d")
        mes = f_pred.month
        dia_mes = f_pred.day
        dia_sem = f_pred.weekday()
        es_fds = 1 if dia_sem >= 5 else 0
        es_feriado = 1 if f_str == "2026-01-01" else 0
        es_quincena = 1 if (14 <= dia_mes <= 16) else 0
        es_fin_mes = 1 if (dia_mes >= 28 or dia_mes <= 2) else 0
        # Temperatura típica de enero en Santiago
        temp_max_c = 30.5

        X_batch = []
        pids_batch = []
        for _, prod in productos.iterrows():
            pid = prod["id_producto"]
            serie = historia[historia["id_producto"] == pid].sort_values("fecha")["unidades_vendidas"].values
            lag_1 = serie[-1]
            lag_7 = serie[-7]
            lag_14 = serie[-14]
            ma_7 = float(np.mean(serie[-7:]))

            X_batch.append([
                pid,
                cat_map_inv.get(prod["categoria"], 0),
                mes,
                dia_mes,
                dia_sem,
                es_fds,
                es_feriado,
                es_quincena,
                es_fin_mes,
                temp_max_c,
                lag_1,
                lag_7,
                lag_14,
                ma_7,
            ])
            pids_batch.append(pid)

        X_df = pd.DataFrame(X_batch, columns=features)
        preds = np.clip(modelo.predict(X_df), 0, None)

        nuevas_filas = []
        for pid, p_val in zip(pids_batch, preds):
            pred_val = round(float(p_val), 1)
            pred_rows.append({
                "fecha": f_str,
                "id_producto": pid,
                "demanda_predicha": pred_val,
            })
            nuevas_filas.append({
                "fecha": f_str,
                "id_producto": pid,
                "unidades_vendidas": pred_val,
            })

        historia = pd.concat([historia, pd.DataFrame(nuevas_filas)], ignore_index=True)

    df_preds = pd.DataFrame(pred_rows)

    # Calcular riesgo de quiebre de stock y pedido sugerido por producto
    resumen = []
    for _, prod in productos.iterrows():
        pid = prod["id_producto"]
        stock = float(inventario[inventario["id_producto"] == pid]["stock_actual"].values[0])
        lead_time = int(prod["lead_time_dias"])
        df_p = df_preds[df_preds["id_producto"] == pid].sort_values("fecha").reset_index(drop=True)

        demanda_14d = df_p["demanda_predicha"].sum()
        demanda_diaria_prom = demanda_14d / 14.0
        stock_seguridad = round(demanda_diaria_prom * 1.5)  # colchón de seguridad

        # Simular día de quiebre
        stock_sim = stock
        fecha_quiebre = "Sin riesgo (>14 días)"
        dias_para_quiebre = 99
        for idx, row in df_p.iterrows():
            stock_sim -= row["demanda_predicha"]
            if stock_sim <= 0:
                fecha_quiebre = row["fecha"]
                dias_para_quiebre = idx + 1
                break

        # Decisión de compra
        if dias_para_quiebre <= lead_time + 2:
            estado = "CRÍTICO - Pedir hoy"
        elif dias_para_quiebre <= 7:
            estado = "ALERTA - Próximos días"
        else:
            estado = "OK"

        pedido_sugerido = max(0, int(np.ceil(demanda_14d + stock_seguridad - stock)))

        resumen.append({
            "id_producto": pid,
            "nombre_producto": prod["nombre_producto"],
            "categoria": prod["categoria"],
            "proveedor": prod["nombre_proveedor"],
            "lead_time_dias": lead_time,
            "stock_actual": int(stock),
            "demanda_14_dias": round(demanda_14d, 1),
            "dias_para_quiebre": dias_para_quiebre,
            "fecha_quiebre": fecha_quiebre,
            "pedido_sugerido": pedido_sugerido,
            "estado": estado,
            "venta_proyectada_clp": int(round(demanda_14d * prod["precio_venta"])),
        })

    df_resumen = pd.DataFrame(resumen).sort_values("dias_para_quiebre")
    return df_preds, df_resumen


if __name__ == "__main__":
    _, df_resumen = generar_pronostico_14_dias()
    print("=== ALERTAS DE INVENTARIO (PRÓXIMOS 14 DÍAS) ===")
    cols = ["nombre_producto", "stock_actual", "demanda_14_dias", "fecha_quiebre", "pedido_sugerido", "estado"]
    print(df_resumen[cols].head(10).to_string(index=False))