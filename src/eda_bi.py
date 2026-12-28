import sqlite3
import pandas as pd

conn = sqlite3.connect("data/almacen.db")

# 1. Top 5 Productos Estrella (por ingreso y margen total)
q_estrella = """
SELECT 
    p.nombre_producto,
    p.categoria,
    SUM(v.unidades_vendidas) AS unidades_totales,
    SUM(v.ingreso_total) AS venta_total_clp,
    SUM(v.margen_bruto) AS margen_total_clp
FROM ventas v
JOIN productos p ON v.id_producto = p.id_producto
GROUP BY p.id_producto, p.nombre_producto, p.categoria
ORDER BY margen_total_clp DESC
LIMIT 5;
"""

# 2. Productos "Hueso" (Capital inmovilizado: mucha plata parada y baja rotación)
q_hueso = """
WITH ventas_anuales AS (
    SELECT id_producto, SUM(unidades_vendidas) AS unidades_anio
    FROM ventas
    GROUP BY id_producto
)
SELECT 
    p.nombre_producto,
    i.stock_actual,
    p.costo_unitario,
    (i.stock_actual * p.costo_unitario) AS capital_inmovilizado_clp,
    COALESCE(v.unidades_anio, 0) AS unidades_vendidas_anio,
    ROUND(i.stock_actual / (COALESCE(v.unidades_anio, 1) / 365.0), 1) AS dias_de_inventario
FROM inventario i
JOIN productos p ON i.id_producto = p.id_producto
LEFT JOIN ventas_anuales v ON i.id_producto = v.id_producto
ORDER BY capital_inmovilizado_clp DESC, dias_de_inventario DESC
LIMIT 5;
"""

# 3. Impacto real de quincena / fin de mes vs días normales
q_quincena = """
SELECT 
    CASE 
        WHEN c.es_quincena = 1 THEN 'Quincena (14-16)'
        WHEN c.es_fin_mes = 1 THEN 'Fin de Mes (28-02)'
        WHEN c.dia_mes BETWEEN 22 AND 26 THEN 'Bajón (22-26)'
        ELSE 'Día Normal'
    END AS periodo_mes,
    ROUND(AVG(venta_diaria), 0) AS venta_promedio_diaria_clp
FROM (
    SELECT fecha, SUM(ingreso_total) AS venta_diaria
    FROM ventas
    GROUP BY fecha
) vd
JOIN calendario c ON vd.fecha = c.fecha
GROUP BY periodo_mes
ORDER BY venta_promedio_diaria_clp DESC;
"""

# 4. Efecto del calor en productos estacionales (>28°C vs <16°C)
q_clima = """
SELECT 
    p.nombre_producto,
    ROUND(AVG(CASE WHEN c.temp_max_c >= 28 THEN v.unidades_vendidas END), 1) AS prom_dias_calor,
    ROUND(AVG(CASE WHEN c.temp_max_c <= 16 THEN v.unidades_vendidas END), 1) AS prom_dias_frio
FROM ventas v
JOIN productos p ON v.id_producto = p.id_producto
JOIN calendario c ON v.fecha = c.fecha
WHERE p.perfil_estacional IN ('calor', 'frio')
GROUP BY p.nombre_producto
ORDER BY prom_dias_calor DESC;
"""

# 5. Detección del quiebre de stock de Hielo (días calurosos de enero con 0 ventas)
q_quiebre = """
SELECT 
    c.fecha,
    c.temp_max_c,
    COALESCE(v.unidades_vendidas, 0) AS hielo_vendido
FROM calendario c
LEFT JOIN ventas v 
    ON c.fecha = v.fecha AND v.id_producto = 24
WHERE c.mes = 1 AND c.temp_max_c >= 25
ORDER BY hielo_vendido ASC, c.temp_max_c DESC
LIMIT 10;
"""

print("--- 1. TOP 5 PRODUCTOS ESTRELLA ---")
print(pd.read_sql(q_estrella, conn))
print("\n--- 2. PRODUCTOS CON CAPITAL INMOVILIZADO ---")
print(pd.read_sql(q_hueso, conn))
print("\n--- 3. VENTA PROMEDIO SEGÚN PERÍODO DEL MES ---")
print(pd.read_sql(q_quincena, conn))
print("\n--- 4. IMPACTO DEL CLIMA ---")
print(pd.read_sql(q_clima, conn))
print("\n--- 5. QUIEBRE DE STOCK DE HIELO ---")
print(pd.read_sql(q_quiebre, conn))

conn.close()