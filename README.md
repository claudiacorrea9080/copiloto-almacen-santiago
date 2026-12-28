# copiloto-almacen-santiago# 🛒 Copiloto IA para Almacenes — Santiago de Chile
🔗 **[Probar la App en Vivo (Streamlit Cloud)](https://copiloto-almacen-santiago-ctfpvheagkbiaer8ptsmaj.streamlit.app)**

Sistema integral de analítica predictiva e inteligencia artificial diseñado para ayudar a un almacén de barrio en Santiago a **optimizar su inventario, evitar quiebres de stock y liberar capital inmovilizado**.

Combina **Business Intelligence (SQL)**, **Machine Learning (XGBoost)**, **Explicabilidad local (SHAP)** y un **Agente Conversacional con *Tool Calling* (Gemini)** dentro de una aplicación web interactiva en **Streamlit**.

---

## 🎯 Problema de Negocio y Hallazgos Clave
A partir de un historial de ventas simulado para 2025 en una base de datos SQLite (`data/almacen.db`), el análisis BI con SQL reveló:
* **Capital inmovilizado (productos "hueso"):** El *Aceite de Trufa Importado 250ml* acumula **147.5 días de inventario** y la *Mermelada Orgánica Sin Azúcar 300g* **107.7 días**, frente a una rotación saludable de **7.4 días** en productos como el *Queso Gauda 250g*.
* **Efecto quincena / fin de mes:** La venta promedio diaria alcanza **$671.391 CLP** en quincena (días 14–16) y **$667.664 CLP** a fin de mes (28–02), frente a **$535.269 CLP** en un día normal y **$425.518 CLP** en el bajón del mes (22–26).
* **Quiebres de stock por clima:** En días de calor extremo en enero (28.0°C a 31.4°C) se detectaron ventas en `0` de bolsas de hielo debido a falta de inventario, no a falta de demanda.

---

## 🚀 Resultados del Modelo Predictivo
Se entrenó un modelo **XGBoost Regressor** con validación temporal estricta (entrenamiento: Ene–Oct 2025 | prueba: Nov–Dic 2025), incorporando variables de rezago (*lags* 1, 7 y 14 días), promedio móvil (`ma_7`), calendario chileno (quincena, fin de mes, feriados) y temperatura máxima.

| Modelo | MAE (unidades/día) | Mejora vs. Baseline |
| :--- | :---: | :---: |
| Baseline (Promedio móvil 7 días) | `3.97` | — |
| **XGBoost Regressor** | **`3.18`** | **`19.8%`** |

---

## 🧠 Arquitectura y Funcionalidades
* **`src/eda_bi.py`**: Consultas SQL clave para análisis de negocio (BI).
* **`src/train.py`**: Feature engineering, validación temporal, evaluación vs. baseline y guardado del modelo en `models/xgb_demanda.joblib`.
* **`src/inventory.py`**: Pronóstico recursivo a 14 días, simulación de fecha exacta de quiebre según el *lead time* del proveedor, cálculo de stock de seguridad y pedido sugerido.
* **`src/explain.py`**: Explicabilidad local con **SHAP** (`TreeExplainer`), traduciendo el aporte en unidades de cada variable a lenguaje natural para el usuario final.
* **`src/agent.py`**: Agente de IA con **Tool Calling** usando `gemini-3.5-flash-lite`. Decide de forma autónoma si consultar datos históricos vía SQL o ejecutar el modelo predictivo XGBoost para responder preguntas sobre el futuro.
* **`app.py`**: Interfaz web en **Streamlit** con navegación lateral, gráficos interactivos en Plotly, tabla filtrable de alertas y chat en tiempo real.

---

## 📁 Estructura del Repositorio
```text
copiloto-almacen-santiago/
├── data/
│   ├── almacen.db              # Base de datos SQLite
│   └── generate_data.py        # Generación de datos sintéticos
├── models/
│   └── xgb_demanda.joblib      # Modelo XGBoost entrenado
├── src/
│   ├── eda_bi.py               # Análisis BI con SQL
│   ├── train.py                # Entrenamiento y evaluación temporal
│   ├── inventory.py            # Motor de alertas y punto de reorden
│   ├── explain.py              # Explicabilidad local con SHAP
│   └── agent.py                # Agente IA con Tool Calling (Gemini)
├── app.py                      # Aplicación web en Streamlit
├── requirements.txt            # Dependencias del proyecto
├── .gitignore                  # Protección de .env y archivos temporales
└── README.md


```

---

## ⚙️ Cómo ejecutar este proyecto localmente

1. **Clonar el repositorio:**
   ```bash
   git clone [https://github.com/claudiacorrea9080/copiloto-almacen-santiago.git](https://github.com/claudiacorrea9080/copiloto-almacen-santiago.git)
   cd copiloto-almacen-santiago
   ```

2. **Instalar dependencias:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configurar la API Key de Gemini:**
   Crea un archivo `.env` en la raíz del proyecto con tu clave gratuita de Google AI Studio:
   ```text
   GEMINI_API_KEY=tu_clave_aqui
   ```

4. **Ejecutar la aplicación web:**
   ```bash
   streamlit run app.py
   ```