# Predicción de tiempos de Q3 en la Fórmula 1 (2006–2024)

Trabajo final del **Diplomado en Análisis de Datos y Machine Learning con Python** — Ruta Fundamentos
Facultad de Ciencias Exactas y Naturales · Universidad de Antioquia

**Autor:** Alejandra Salamanca · **Entrega:** 06/12/2026

---

## ¿Qué es?

Un modelo de *machine learning* que predice el **tiempo de vuelta (en segundos) de cada piloto en la Q3** de la clasificación de la Fórmula 1. Usa el circuito y sus características físicas, junto con el rendimiento reciente de la escudería y del piloto.

### Pregunta de investigación

> ¿Qué tanto se puede predecir el tiempo de vuelta en la Q3 de la clasificación de la Fórmula 1 a partir del circuito (y sus características físicas) y del rendimiento histórico de la escudería y el piloto?

### Hipótesis

- **H1.** La forma reciente de piloto y escudería permite predecir la **diferencia de cada piloto con la pole** mejor que una línea base ingenua.
- **H2.** Combinando una referencia física del circuito con esa forma, el tiempo de Q3 se predice antes del fin de semana con un **MAE inferior a 1 segundo** en sesiones secas.

## El ciclo en cuatro notebooks

| Notebook | Qué hace | Produce |
|---|---|---|
| **01_eda** (este) | Carga los datos crudos y los explora: qué hay, qué falta, cómo se distribuye el tiempo de Q3 y qué problemas hay que resolver | Figuras + `reports/eda_decisiones.json` |
| 02_preparacion | Limpieza y *feature engineering* (variables físicas, referencia de tiempo, forma de piloto y escudería) | `datalake/processed/q3_features_2006_2024.csv` |
| 03_entrenamiento | Línea base y modelos, validación cruzada temporal, ajuste de hiperparámetros y selección | `models/*.joblib` |
| 04_evaluacion | Evaluación en prueba (2023–2024), visualizaciones, importancia de variables y conclusiones | Métricas + figuras finales |

Las funciones reutilizables viven en el paquete propio **`src/`** (`src/datos.py` y `src/modelo.py`), que se importa desde todos los notebooks.

### Enfoque

El tiempo de Q3 se descompone en dos partes, y cada una tiene su propio modelo:

```
q3_s = t_esperado × r_sesion × (1 + gap_pole / 100)
       \____ modelo de sesión ___/  \__ modelo de piloto __/
```

- **Modelo de sesión:** predice qué tan rápida será la pole a partir de una referencia física del trazado (pole de la última edición seca, corregida por el ritmo de la temporada).
- **Modelo de piloto:** predice la diferencia porcentual de cada piloto con la pole a partir de la forma reciente de la escudería y del piloto.

### Resultados principales (prueba: temporadas 2023–2024, nunca vistas en el entrenamiento)

| Qué se predice | Modelo final | Línea base ingenua |
|---|---|---|
| Diferencia con la pole (sesiones secas) | **0,39 %** | 0,49 % |
| Tiempo de Q3 antes del fin de semana (sesiones secas) | **MAE 1,24 s** · RMSE 1,84 s | MAE 1,27 s · RMSE 2,04 s |
| Tiempo de Q3 conociendo la Q2 (escenario «en vivo») | **MAE 0,55 s** | MAE 0,56 s |

Modelo final: **Random Forest** (sesión) + **Gradient Boosting ajustado** (piloto).

- **H1 se cumple:** la forma de piloto y escudería mejora en un 20 % la predicción de la diferencia con la pole. La variable más importante es la diferencia reciente de la escudería en la Q3.
- **H2 no se cumple antes del fin de semana:** la mayor parte del error (~1,2 s) viene del **ritmo de la sesión** (condiciones de la pista ese día), que la base de datos no permite anticipar. Con la información de la Q2 el error sí baja de 1 segundo.

> Las cifras exactas se generan en `notebooks/04_evaluacion.ipynb` y se guardan en `reports/resumen_resultados.json`.

---

## ¿Por qué?

- **Interés analítico:** la F1 es un laboratorio de datos donde se mezclan física (aerodinámica, longitud y curvas del circuito), tecnología (reglamentos que cambian los autos) y factor humano (pilotos).
- **Pregunta honesta sobre los límites de la predicción:** el proyecto no solo busca un buen modelo. También quiere entender **qué parte del tiempo de vuelta es predecible** (el orden de pilotos y equipos) y cuál no (las condiciones de cada sesión).
- **Cubre el ciclo completo de ML:** datos tabulares reales, EDA, *feature engineering* con sentido físico, línea base, varios modelos, validación cruzada temporal sin fuga de datos, ajuste de hiperparámetros y explicabilidad.

---

## Datos

**Fuente:** base histórica de la Fórmula 1 en Kaggle, construida a partir de la API de Ergast:
_Formula 1 World Championship (1950 – 2024)_ — <https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020>

Los CSV originales se guardan **sin modificar** en `datalake/raw/`. Se usan:

| Archivo | Para qué |
|---|---|
| `qualifying.csv` | Tiempos de Q1, Q2 y Q3 (variable objetivo) |
| `races.csv` | Año, ronda, fecha y circuito de cada Gran Premio |
| `circuits.csv` | Circuito y altitud |
| `drivers.csv`, `constructors.csv` | Pilotos y escuderías |
| `driver_standings.csv`, `constructor_standings.csv` | Posición en el campeonato antes de cada carrera |

Los demás archivos de la base (`lap_times`, `pit_stops`, `results`, etc.) describen la carrera y no se usan.

**Periodo:** 2006–2024, desde que existe el formato Q1/Q2/Q3. Se usan datos de 2003–2005 solo como historial para calcular variables.

**Dato complementario:** la longitud, el número de curvas y el nivel de carga aerodinámica de cada trazado no vienen en Kaggle. Se agregaron a mano en `src/datos.py` a partir de las páginas de Wikipedia de cada circuito.

---

## Estructura del repositorio

```
mi-proyecto/
├── README.md                  # este archivo
├── requirements.txt           # librerías necesarias
├── datalake/
│   ├── raw/                   # CSV originales de Kaggle (no se editan)
│   └── processed/             # q3_features_2006_2024.csv (lo genera 02)
├── src/
│   ├── __init__.py
│   ├── datos.py               # carga, limpieza y construcción de variables
│   └── modelo.py              # variables, pipelines, validación temporal y métricas
├── notebooks/
│   ├── 01_eda.ipynb           # análisis exploratorio y decisiones de limpieza
│   ├── 02_preparacion.ipynb   # limpieza y feature engineering
│   ├── 03_entrenamiento.ipynb # línea base, modelos, validación cruzada y selección
│   └── 04_evaluacion.ipynb    # evaluación en prueba, gráficos y conclusiones
├── models/                    # modelos entrenados (.joblib) + seleccion.json
├── reports/
│   ├── figures/               # gráficos generados por los notebooks
│   └── articulo.pdf           # artículo final
└── .gitignore
```

---

## ¿Cómo ejecutarlo?

### 1. Clonar el repositorio

```bash
git clone https://github.com/<tu-usuario>/<tu-repositorio>.git
cd <tu-repositorio>
```

### 2. Crear el entorno e instalar dependencias

Se necesita **Python 3.10 o superior**.

```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
pip install jupyter        # o usa la extensión de Jupyter de VS Code
```

### 3. Descargar los datos

1. Descarga la base desde el enlace de Kaggle de la sección **Datos**.
2. Descomprime los CSV en `datalake/raw/`. Deben quedar así: `datalake/raw/qualifying.csv`, `datalake/raw/races.csv`, etc.

### 4. Ejecutar los notebooks en orden

| Orden | Notebook | Genera |
|---|---|---|
| 1 | `01_eda.ipynb` | Figuras del EDA + `reports/eda_decisiones.json` |
| 2 | `02_preparacion.ipynb` | `datalake/processed/q3_features_2006_2024.csv` |
| 3 | `03_entrenamiento.ipynb` | `models/modelo_q3_final.joblib`, candidatos y `seleccion.json` |
| 4 | `04_evaluacion.ipynb` | `reports/metricas_prueba.csv`, `reports/resumen_resultados.json` y figuras finales |

Cada notebook depende del anterior. Se pueden abrir desde la carpeta `notebooks/` o desde la raíz del proyecto: el código encuentra solo la carpeta `src/`. La ejecución completa tarda unos pocos minutos (el más lento es `03`, por la búsqueda de hiperparámetros).

### 5. Usar el modelo guardado

```python
import joblib, pandas as pd
from src.modelo import predecir_q3

paquete = joblib.load("models/modelo_q3_final.joblib")
datos = pd.read_csv("datalake/processed/q3_features_2006_2024.csv")
ejemplo = datos[datos["raceId"] == datos["raceId"].max()]   # última clasificación
ejemplo["q3_predicho_s"] = predecir_q3(ejemplo, paquete)
print(ejemplo[["driverRef", "q3_s", "q3_predicho_s"]])
```

---

## Metodología en breve

- **Limpieza:** se descartan las filas sin Q3 y las vueltas a más de un 7 % de la pole en sesiones secas (vueltas abortadas). Las sesiones con probable lluvia (pole más de un 5 % más lenta de lo normal) se marcan como atípicas: se excluyen del entrenamiento y las métricas se reportan con y sin ellas.
- **Variables:**
  - Físicas: curvas por km, carga aerodinámica, densidad del aire según la altitud, velocidad de referencia.
  - De reglamento: ritmo de la temporada, años de cambio técnico, Q3 con combustible de carrera (2006–2009).
  - De forma reciente: posición media y diferencia con la pole de piloto y escudería en sus últimas 5 carreras, y posición en el campeonato.
- **Sin fuga de datos:** toda variable histórica usa solo carreras anteriores (`shift(1)`). El preprocesamiento va dentro de un `Pipeline` de scikit-learn, y la división es temporal (entrenamiento 2006–2022, prueba 2023–2024).
- **Modelos comparados:** línea base ingenua, Regresión Lineal, Ridge, Random Forest y Gradient Boosting (XGBoost si está instalado).
- **Validación:** validación cruzada temporal de ventana creciente (se valida año a año, de 2018 a 2022). Hiperparámetros ajustados con `GridSearchCV` y `RandomizedSearchCV`.
- **Explicabilidad:** importancia de variables por permutación.

## Limitaciones

- La base de Kaggle **no incluye clima, temperatura de pista ni neumáticos**, por lo que el ritmo de cada sesión no se puede anticipar y la lluvia se detecta con una regla heurística.
- La tabla de trazados (longitud, curvas, carga aerodinámica) se construyó a mano.
- En 2023–2024 la parrilla estuvo mucho más apretada que en los años de entrenamiento (cambio de distribución).
- La Q3 solo tiene 10 pilotos por sesión: ~2.900 filas de entrenamiento y ~300 sesiones.

---

## Uso de inteligencia artificial

Parte del código y de la redacción se desarrolló con ayuda de un asistente de inteligencia artificial (Claude, Anthropic). El autor revisó, ejecutó y validó todo el contenido.

## Licencia y créditos

Datos: Ergast Developer API, vía Kaggle. Proyecto con fines académicos.
