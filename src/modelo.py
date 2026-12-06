"""
modelo.py — Variables, pipelines, validación temporal y métricas para el modelo de tiempos de Q3.

    from src.modelo import crear_pipeline, LineaBaseIngenua, evaluar_cv, ...

El tiempo de Q3 se descompone en dos submodelos:

    q3_s = t_esperado_s * r_sesion * (1 + gap_pole_pct / 100)
           \\_____ modelo de sesión ____/   \\__ modelo de piloto __/
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Variables y división temporal
# ---------------------------------------------------------------------------
ANIO_PRUEBA = 2023                              # prueba: 2023-2024 ; entrenamiento: 2006-2022
ANIOS_VALIDACION = [2018, 2019, 2020, 2021, 2022]

VAR_SESION = ["curvas_por_km", "carga_aero", "callejero", "densidad_aire", "vel_ref_kmh",
              "anios_desde_ref", "ref_estimada", "ritmo_temporada", "combustible_q3",
              "cambio_reglamento", "round"]

VAR_PILOTO = ["pil_pos_ult5", "pil_pos_circuito", "pil_experiencia", "pil_gap_q3_ult5",
              "esc_pos_ult5", "esc_gap_q3_ult5", "pil_campeonato", "esc_campeonato", "edad",
              "combustible_q3", "cambio_reglamento", "curvas_por_km", "carga_aero", "callejero", "longitud_km"]
VAR_CAT_PILOTO = ["linaje"]

VAR_IDENTIDAD_NUM = ["year", "round"]
VAR_IDENTIDAD_CAT = ["era", "circuitRef"]

VAR_VIVO = list(dict.fromkeys(VAR_PILOTO + VAR_SESION + ["q2_gap_pct", "q2_mejor_ratio"]))


def dividir_entreno_prueba(q3, anio_prueba=ANIO_PRUEBA, quitar_atipicas_entreno=True):
    """Entrenamiento = años < anio_prueba (sin sesiones atípicas); prueba = el resto (todas)."""
    entreno = q3[q3["year"] < anio_prueba]
    if quitar_atipicas_entreno:
        entreno = entreno[entreno["sesion_atipica"] == 0]
    prueba = q3[q3["year"] >= anio_prueba]
    return entreno.reset_index(drop=True), prueba.reset_index(drop=True)


def pliegues_temporales(anios, anios_validacion=ANIOS_VALIDACION):
    """Validación cruzada de ventana creciente: entrena con años < a y valida en el año a."""
    anios = np.asarray(anios)
    return [(np.where(anios < a)[0], np.where(anios == a)[0]) for a in anios_validacion]


# ---------------------------------------------------------------------------
# Modelos
# ---------------------------------------------------------------------------
class LineaBaseIngenua(BaseEstimator, RegressorMixin):
    """Predice siempre la mediana del entrenamiento (no usa ninguna variable)."""
    def fit(self, X, y):
        self.valor_ = float(np.median(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.valor_)


def crear_preprocesador(var_num, var_cat=()):
    """Numéricas: mediana + indicador de faltante + escalado. Categóricas: moda + One-Hot."""
    num = Pipeline([("imputar", SimpleImputer(strategy="median", add_indicator=True)),
                    ("escalar", StandardScaler())])
    transformadores = [("num", num, list(var_num))]
    if var_cat:
        cat = Pipeline([("imputar", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
        transformadores.append(("cat", cat, list(var_cat)))
    return ColumnTransformer(transformadores)          # las columnas no listadas se descartan


def crear_pipeline(modelo, var_num, var_cat=()):
    """Pipeline preprocesamiento + modelo: el preprocesamiento se ajusta solo con datos de entrenamiento."""
    return Pipeline([("prep", crear_preprocesador(var_num, var_cat)), ("modelo", modelo)])


# ---------------------------------------------------------------------------
# Métricas y evaluación
# ---------------------------------------------------------------------------
def metricas(real, pred):
    real, pred = np.asarray(real, dtype=float), np.asarray(pred, dtype=float)
    return {"MAE": mean_absolute_error(real, pred),
            "RMSE": float(np.sqrt(mean_squared_error(real, pred))),
            "R2": r2_score(real, pred)}


def evaluar_cv(modelo, X, y, pliegues):
    """Métricas medias de la validación cruzada temporal."""
    filas = []
    for tr, va in pliegues:
        modelo.fit(X.iloc[tr], y.iloc[tr])
        filas.append(metricas(y.iloc[va], modelo.predict(X.iloc[va])))
    return pd.Series(pd.DataFrame(filas).mean())


def tiempo_q3(pole, gap_pct):
    """Tiempo de Q3 a partir de la pole y la diferencia porcentual con ella."""
    return np.asarray(pole) * (1 + np.asarray(gap_pct) / 100)


def predecir_q3(datos, paquete):
    """Tiempo de Q3 (s) con el paquete guardado en models/ (modelo de sesión + modelo de piloto)."""
    r_sesion = paquete["modelo_sesion"].predict(datos[paquete["var_sesion"]])
    gap = paquete["modelo_piloto"].predict(datos[paquete["var_piloto"]])
    return datos["t_esperado_s"].to_numpy() * r_sesion * (1 + gap / 100)


def descomponer_error(datos, pred_s):
    """MAE total, de nivel de sesión (error medio por sesión) y dentro de la sesión (orden de pilotos)."""
    d = datos[["raceId", "q3_s"]].copy()
    d["error_s"] = np.asarray(pred_s) - d["q3_s"].to_numpy()
    media = d.groupby("raceId")["error_s"].transform("mean")
    return pd.Series({"Error total": d["error_s"].abs().mean(),
                      "Error de nivel de sesión": d.groupby("raceId")["error_s"].mean().abs().mean(),
                      "Error dentro de la sesión (orden de pilotos)": (d["error_s"] - media).abs().mean()})
