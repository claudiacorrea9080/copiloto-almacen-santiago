import sqlite3
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os

# Semilla fija para reproducibilidad
np.random.seed(42)

# Crear carpeta data si no existe
os.makedirs("data", exist_ok=True)
DB_PATH = "data/almacen.db"

# ---------------------------------------------------------
# 1. PROVEEDORES (con lead time realista en días)
# ---------------------------------------------------------
proveedores = [
    (1, "Distribuidora Central Bebidas", 2, "Lunes y Jueves"),
    (2, "Lácteos del Sur S.A.", 1, "Diario"),
    (3, "Panadería Industrial Santiago", 1, "Diario"),
    (4, "Abarrotes Mayorista Lo Valledor", 3, "Martes y Viernes"),
    (5, "Congelados y Hielos Cordillera", 2, "Miércoles y Sábado"),
    (6, "Frutas y Verduras La Vega", 1, "Lunes, Miércoles y Viernes"),
    (7, "Importadora Gourmet Chile", 5, "Lunes"),
]
df_proveedores = pd.DataFrame(
    proveedores,
    columns=["id_proveedor", "nombre_proveedor", "lead_time_dias", "dias_reparto"]
)

# ---------------------------------------------------------
# 2. CATÁLOGO DE 30 PRODUCTOS CHILENOS
# (id, nombre, categoria, id_prov, costo, precio, demanda_base, perfil_estacional)
# perfiles: 'calor', 'frio', 'fin_semana', 'constante', 'hueso', 'fiestas_patrias'
# ---------------------------------------------------------
productos = [
    # Lácteos y Panadería
    (1, "Leche Entera 1L", "Lácteos", 2, 780, 1190, 18, "constante"),
    (2, "Leche Descremada 1L", "Lácteos", 2, 790, 1250, 10, "constante"),
    (3, "Yogurt Batido Frutilla", "Lácteos", 2, 220, 390, 22, "calor"),
    (4, "Queso Gauda 250g", "Lácteos", 2, 1650, 2490, 9, "fin_semana"),
    (5, "Mantequilla 250g", "Lácteos", 2, 1500, 2290, 6, "constante"),
    (6, "Pan Marraqueta (kg)", "Panadería", 3, 1150, 1890, 25, "constante"),
    (7, "Pan Hallulla (kg)", "Panadería", 3, 1150, 1890, 20, "constante"),
    (8, "Huevos Blancos (12 un)", "Huevos", 6, 2100, 3190, 14, "constante"),
    # Bebidas y Líquidos
    (9, "Coca-Cola 1.5L", "Bebidas", 1, 1100, 1790, 16, "fin_semana"),
    (10, "Coca-Cola Zero 1.5L", "Bebidas", 1, 1100, 1790, 12, "fin_semana"),
    (11, "Agua Mineral Sin Gas 1.5L", "Bebidas", 1, 520, 990, 15, "calor"),
    (12, "Jugo en Polvo Naranja", "Bebidas", 1, 190, 350, 20, "calor"),
    (13, "Cerveza Lager Lata 473cc", "Alcoholes", 1, 680, 1190, 14, "fin_semana"),
    (14, "Bebida Energética 473cc", "Bebidas", 1, 890, 1490, 10, "constante"),
    # Abarrotes
    (15, "Arroz Grado 1 (1kg)", "Abarrotes", 4, 850, 1390, 11, "constante"),
    (16, "Fideos Tallarines 400g", "Abarrotes", 4, 580, 990, 15, "frio"),
    (17, "Aceite Vegetal 900ml", "Abarrotes", 4, 1350, 2090, 8, "constante"),
    (18, "Azúcar Blanca 1kg", "Abarrotes", 4, 720, 1190, 9, "constante"),
    (19, "Té Negro (20 bolsitas)", "Abarrotes", 4, 650, 1090, 10, "frio"),
    (20, "Café Instantáneo 170g", "Abarrotes", 4, 3400, 4990, 5, "frio"),
    (21, "Sopa en Sobre Pollo", "Abarrotes", 4, 320, 590, 11, "frio"),
    (22, "Atún en Agua Lata", "Abarrotes", 4, 920, 1490, 10, "constante"),
    (23, "Sal Fina 1kg", "Abarrotes", 4, 280, 550, 4, "constante"),
    # Congelados y Estacionales
    (24, "Bolsa de Hielo 2kg", "Congelados", 5, 650, 1290, 8, "calor"),
    (25, "Helado Paleta Agua", "Congelados", 5, 320, 690, 12, "calor"),
    (26, "Carbón Vegetal 2.5kg", "Estacional", 4, 1600, 2790, 4, "fiestas_patrias"),
    (27, "Empanadas de Pino (pack 4)", "Estacional", 3, 2800, 4490, 3, "fiestas_patrias"),
    # Snacks
    (28, "Papas Fritas Bolsa 150g", "Snacks", 4, 950, 1690, 11, "fin_semana"),
    # Productos "Hueso" (plata parada / muy baja rotación)
    (29, "Aceite de Trufa Importado 250ml", "Gourmet", 7, 9800, 14990, 0.25, "hueso"),
    (30, "Mermelada Orgánica Sin Azúcar 300g", "Gourmet", 7, 3600, 5490, 0.4, "hueso"),
]
df_productos = pd.DataFrame(
    productos,
    columns=[
        "id_producto", "nombre_producto", "categoria", "id_proveedor",
        "costo_unitario", "precio_venta", "demanda_base", "perfil_estacional"
    ]
)

# ---------------------------------------------------------
# 3. CALENDARIO Y CLIMA DE SANTIAGO (12 MESES)
# ---------------------------------------------------------
fecha_inicio = datetime(2025, 1, 1)
fechas = [fecha_inicio + timedelta(days=i) for i in range(365)]

feriados_chile_2025 = {
    "2025-01-01": "Año Nuevo",
    "2025-04-18": "Viernes Santo",
    "2025-04-19": "Sábado Santo",
    "2025-05-01": "Día del Trabajo",
    "2025-05-21": "Glorias Navales",
    "2025-06-20": "Pueblos Indígenas",
    "2025-06-29": "San Pedro y San Pablo",
    "2025-07-16": "Virgen del Carmen",
    "2025-08-15": "Asunción de la Virgen",
    "2025-09-18": "Independencia Nacional",
    "2025-09-19": "Glorias del Ejército",
    "2025-10-12": "Encuentro de Dos Mundos",
    "2025-10-31": "Iglesias Evangélicas",
    "2025-11-01": "Todos los Santos",
    "2025-12-08": "Inmaculada Concepción",
    "2025-12-25": "Navidad",
}

cal_rows = []
for f in fechas:
    fecha_str = f.strftime("%Y-%m-%d")
    mes = f.month
    dia_sem = f.weekday()  # 0=Lunes, 6=Domingo
    dia_mes = f.day

    # Temperatura máxima simulada para Santiago (curva senoidal anual)
    temp_media_mes = 20.5 + 10.0 * np.cos(2 * np.pi * (mes - 1) / 12)
    temp_max = round(np.random.normal(temp_media_mes, 2.8), 1)
    es_feriado = 1 if fecha_str in feriados_chile_2025 else 0
    nombre_feriado = feriados_chile_2025.get(fecha_str, "")

    # Quincena y fin de mes (sueldos en Chile)
    es_quincena = 1 if (14 <= dia_mes <= 16) else 0
    es_fin_mes = 1 if (dia_mes >= 28 or dia_mes <= 2) else 0

    cal_rows.append((
        fecha_str, f.year, mes, dia_mes, dia_sem,
        1 if dia_sem >= 5 else 0, es_feriado, nombre_feriado,
        es_quincena, es_fin_mes, temp_max
    ))

df_calendario = pd.DataFrame(
    cal_rows,
    columns=[
        "fecha", "anio", "mes", "dia_mes", "dia_semana",
        "es_fin_semana", "es_feriado", "nombre_feriado",
        "es_quincena", "es_fin_mes", "temp_max_c"
    ]
)

# ---------------------------------------------------------
# 4. GENERACIÓN DE VENTAS DIARIAS CON PATRONES REALES
# ---------------------------------------------------------
ventas_rows = []
id_venta = 1

for _, cal in df_calendario.iterrows():
    fecha = cal["fecha"]
    temp = cal["temp_max_c"]
    es_fds = cal["es_fin_semana"]
    es_quincena = cal["es_quincena"]
    es_fin_mes = cal["es_fin_mes"]
    dia_mes = cal["dia_mes"]
    mes = cal["mes"]

    for _, prod in df_productos.iterrows():
        base = prod["demanda_base"]
        perfil = prod["perfil_estacional"]
        mult = 1.0

        # Efecto quincena / fin de mes / bajón del 22 al 26
        if es_quincena or es_fin_mes:
            mult *= 1.25
        elif 22 <= dia_mes <= 26:
            mult *= 0.80

        # Efecto según perfil del producto
        if perfil == "calor":
            if temp > 28:
                mult *= 1.75
            elif temp > 24:
                mult *= 1.30
            elif temp < 16:
                mult *= 0.45
        elif perfil == "frio":
            if temp < 15:
                mult *= 1.65
            elif temp > 27:
                mult *= 0.55
        elif perfil == "fin_semana":
            if es_fds or cal["es_feriado"]:
                mult *= 1.70
            if temp > 27:
                mult *= 1.20
        elif perfil == "fiestas_patrias":
            if mes == 9 and 14 <= dia_mes <= 20:
                mult *= 4.5
            elif es_fds and temp > 22:
                mult *= 1.6
        elif perfil == "hueso":
            mult *= 1.0

        # Simulación de Poisson + pequeño ruido
        unidades = int(np.random.poisson(max(0.05, base * mult)))

        # Problema real inyectado: Quiebre de stock de Hielo el 18 y 19 de enero 2025
        if prod["id_producto"] == 24 and fecha in ["2025-01-18", "2025-01-19"]:
            unidades = 0

        if unidades > 0:
            ingreso = unidades * prod["precio_venta"]
            costo = unidades * prod["costo_unitario"]
            ventas_rows.append((
                id_venta, fecha, prod["id_producto"],
                unidades, prod["precio_venta"], ingreso, ingreso - costo
            ))
            id_venta += 1

df_ventas = pd.DataFrame(
    ventas_rows,
    columns=[
        "id_venta", "fecha", "id_producto",
        "unidades_vendidas", "precio_unitario", "ingreso_total", "margen_bruto"
    ]
)

# ---------------------------------------------------------
# 5. INVENTARIO ACTUAL (foto al cierre del año)
# ---------------------------------------------------------
inv_rows = []
for _, prod in df_productos.iterrows():
    pid = prod["id_producto"]
    base = prod["demanda_base"]

    if prod["perfil_estacional"] == "hueso":
        # Mucho stock parado en productos hueso
        stock_actual = np.random.randint(35, 55)
    elif pid in [1, 6, 9, 24]:
        # Productos críticos con poco stock (para que salte alerta de quiebre)
        stock_actual = int(base * np.random.uniform(1.0, 2.2))
    else:
        stock_actual = int(base * np.random.uniform(4.0, 10.0))

    inv_rows.append((pid, stock_actual, "2025-12-31"))

df_inventario = pd.DataFrame(
    inv_rows,
    columns=["id_producto", "stock_actual", "fecha_actualizacion"]
)

# ---------------------------------------------------------
# 6. GUARDAR TODO EN SQLITE
# ---------------------------------------------------------
conn = sqlite3.connect(DB_PATH)
df_proveedores.to_sql("proveedores", conn, if_exists="replace", index=False)
df_productos.to_sql("productos", conn, if_exists="replace", index=False)
df_calendario.to_sql("calendario", conn, if_exists="replace", index=False)
df_ventas.to_sql("ventas", conn, if_exists="replace", index=False)
df_inventario.to_sql("inventario", conn, if_exists="replace", index=False)
conn.close()

print(f"Base de datos creada con éxito en: {DB_PATH}")
print(f"Total registros de ventas: {len(df_ventas):,}")
print(f"Venta total anual: ${df_ventas['ingreso_total'].sum():,.0f} CLP")