import os
import sqlite3
import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types
from src.inventory import generar_pronostico_14_dias

# Cargar la API key desde el archivo .env
load_dotenv()

DB_PATH = "data/almacen.db"

# Esquema exacto de tus tablas para que la IA no invente nombres de columnas
ESQUEMA_DB = """
Tablas disponibles en SQLite (data/almacen.db):
1. proveedores (id_proveedor, nombre_proveedor, lead_time_dias, dias_reparto)
2. productos (id_producto, nombre_producto, categoria, id_proveedor, costo_unitario, precio_venta, demanda_base, perfil_estacional)
3. calendario (fecha, anio, mes, dia_mes, dia_semana, es_fin_semana, es_feriado, nombre_feriado, es_quincena, es_fin_mes, temp_max_c)
4. ventas (id_venta, fecha, id_producto, unidades_vendidas, precio_unitario, ingreso_total, margen_bruto)
5. inventario (id_producto, stock_actual, fecha_actualizacion)
"""


# ---------------------------------------------------------
# HERRAMIENTA 1: Consultar el pasado con SQL
# ---------------------------------------------------------
def consultar_sql(query_sql: str) -> str:
    """
    Ejecuta una consulta SQL SELECT en la base de datos SQLite del almacén
    para responder preguntas históricas sobre ventas, margen, productos,
    inventario actual, clima o quincena.
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql(query_sql, conn)
        conn.close()
        if df.empty:
            return "La consulta no devolvió resultados."
        return df.head(20).to_string(index=False)
    except Exception as e:
        return f"Error al ejecutar SQL: {str(e)}"


# ---------------------------------------------------------
# HERRAMIENTA 2: Consultar el futuro con tu modelo XGBoost
# ---------------------------------------------------------
def obtener_alertas_y_prediccion(filtro_estado: str = "TODOS") -> str:
    """
    Usa el modelo predictivo XGBoost para obtener la demanda proyectada
    a 14 días, la fecha estimada de quiebre de stock y el pedido sugerido.
    filtro_estado puede ser: 'TODOS', 'CRITICO', 'ALERTA'.
    """
    try:
        _, df_resumen = generar_pronostico_14_dias()
        if filtro_estado.upper() == "CRITICO":
            df_resumen = df_resumen[df_resumen["estado"].str.contains("CRÍTICO")]
        elif filtro_estado.upper() == "ALERTA":
            df_resumen = df_resumen[df_resumen["estado"].str.contains("ALERTA|CRÍTICO")]

        cols = [
            "nombre_producto",
            "stock_actual",
            "demanda_14_dias",
            "fecha_quiebre",
            "pedido_sugerido",
            "estado",
            "venta_proyectada_clp",
        ]
        return df_resumen[cols].head(15).to_string(index=False)
    except Exception as e:
        return f"Error al ejecutar el modelo predictivo: {str(e)}"


# ---------------------------------------------------------
# FUNCIÓN PRINCIPAL DEL CHAT
# ---------------------------------------------------------
def responder_pregunta(pregunta_usuario: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return "Falta configurar GEMINI_API_KEY en el archivo .env."

    client = genai.Client(api_key=api_key)

    instruccion_sistema = f"""
    Eres el Copiloto IA de un almacén de barrio en Santiago de Chile.
    Tu usuaria es la dueña del almacén: responde siempre en español claro, cercano y directo,
    con montos en pesos chilenos (CLP) y sin tecnicismos innecesarios.

    Tienes 2 herramientas:
    - consultar_sql: úsala para preguntas del PASADO o datos actuales (ventas históricas, margen, productos hueso, clima, quincena).
    - obtener_alertas_y_prediccion: úsala para preguntas del FUTURO (qué se va a acabar, cuánto venderé los próximos 14 días, qué debo pedir hoy).

    {ESQUEMA_DB}
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=pregunta_usuario,
        config=types.GenerateContentConfig(
            system_instruction=instruccion_sistema,
            tools=[consultar_sql, obtener_alertas_y_prediccion],
            temperature=0.2,
        ),
    )
    return response.text


if __name__ == "__main__":
    print("--- PRUEBA 1 (PASADO -> debería usar SQL) ---")
    print(responder_pregunta("¿Cuáles fueron los 3 productos que más margen dejaron en el año?"))

    print("\n--- PRUEBA 2 (FUTURO -> debería usar XGBoost) ---")
    print(responder_pregunta("¿Qué productos están en estado crítico y cuánto debería pedir hoy?"))