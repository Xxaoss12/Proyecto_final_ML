"""
datos.py — Carga, limpieza y construcción de variables para predecir tiempos de Q3 en la F1.

Lo usan los notebooks 01_eda, 02_preparacion, 03_entrenamiento y 04_evaluacion:

    from src.datos import rutas_proyecto, cargar_raw, unir_tablas, ...

Regla de oro: toda variable histórica se calcula solo con información ANTERIOR
a la clasificación que se quiere predecir (shift(1) antes de cualquier promedio).
"""
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Parámetros de limpieza (justificados en 01_eda.ipynb)
# ---------------------------------------------------------------------------
ANIO_INICIO = 2006            # primer año con formato Q1/Q2/Q3
ANIO_HISTORIAL = 2003         # años previos usados solo como historial
UMBRAL_ATIPICA = 1.05         # pole >5 % más lenta que la mediana del año -> sesión atípica (lluvia)
UMBRAL_ATIPICA_ESTIMADA = 1.12  # umbral más tolerante si la referencia del trazado es una estimación física
UMBRAL_VUELTA_PCT = 7.0       # vuelta de Q3 >7 % más lenta que la pole en sesión seca -> no representativa
UMBRAL_RITMO = 1.05           # filtro causal del ritmo de temporada
ANIOS_CAMBIO_REGLAMENTO = [2009, 2014, 2017, 2022]


# ---------------------------------------------------------------------------
# Rutas y carga
# ---------------------------------------------------------------------------
def rutas_proyecto(desde=None):
    """Devuelve las rutas del repositorio buscando hacia arriba la carpeta 'datalake'."""
    actual = Path(desde or Path.cwd()).resolve()
    for carpeta in [actual, *actual.parents]:
        if (carpeta / "datalake").exists():
            raiz = carpeta
            break
    else:
        raise FileNotFoundError("No encuentro la carpeta 'datalake' en este directorio ni en sus padres.")
    rutas = {
        "raiz": raiz,
        "raw": raiz / "datalake" / "raw",
        "processed": raiz / "datalake" / "processed",
        "models": raiz / "models",
        "reports": raiz / "reports",
        "figuras": raiz / "reports" / "figures",
    }
    for clave in ("processed", "models", "figuras"):
        rutas[clave].mkdir(parents=True, exist_ok=True)
    return rutas


TABLAS = ["qualifying", "races", "circuits", "drivers", "constructors",
          "driver_standings", "constructor_standings"]


def cargar_raw(ruta_raw, tablas=TABLAS):
    """Lee los CSV originales de Kaggle/Ergast (los '\\N' se convierten en NaN). No modifica los archivos."""
    return {t: pd.read_csv(Path(ruta_raw) / f"{t}.csv", na_values=["\\N"]) for t in tablas}


def a_segundos(t):
    """'1:26.572' -> 86.572 ; vacío -> NaN."""
    if pd.isna(t) or t == "":
        return np.nan
    minutos, segundos = str(t).split(":")
    return int(minutos) * 60 + float(segundos)


def unir_tablas(raw):
    """Une clasificación + carrera + circuito + piloto + escudería, convierte tiempos y ordena por fecha."""
    races = raw["races"].copy()
    races["date"] = pd.to_datetime(races["date"])
    df = (raw["qualifying"]
          .merge(races[["raceId", "year", "round", "circuitId", "name", "date"]], on="raceId")
          .merge(raw["circuits"][["circuitId", "circuitRef", "alt"]], on="circuitId")
          .merge(raw["drivers"][["driverId", "driverRef", "code", "dob"]], on="driverId")
          .merge(raw["constructors"][["constructorId", "constructorRef", "name"]]
                 .rename(columns={"name": "constructor"}), on="constructorId")
          .rename(columns={"name": "gran_premio"})
          .sort_values(["date", "position"])
          .reset_index(drop=True))
    for col in ["q1", "q2", "q3"]:
        df[f"{col}_s"] = df[col].map(a_segundos)
    df["linaje"] = df["constructorRef"].map(LINAJE).fillna("otro")
    return df


# ---------------------------------------------------------------------------
# Trazados: longitud, curvas, carga aerodinámica (tabla construida a mano;
# fuente: páginas de Wikipedia de cada circuito — VERIFICAR antes de publicar)
# circuitRef: ([(año_desde, año_hasta, longitud_km, n_curvas), ...], carga_aero 1-3, callejero 0/1)
# ---------------------------------------------------------------------------
TRAZADOS = {
    "albert_park":    ([(2000, 2021, 5.303, 16), (2022, 2099, 5.278, 14)], 2, 1),
    "sepang":         ([(2000, 2099, 5.543, 15)], 2, 0),
    "bahrain":        ([(2000, 2009, 5.412, 15), (2010, 2010, 6.299, 23), (2011, 2099, 5.412, 15)], 2, 0),
    "catalunya":      ([(2000, 2006, 4.627, 16), (2007, 2022, 4.655, 16), (2023, 2099, 4.657, 14)], 3, 0),
    "istanbul":       ([(2000, 2099, 5.338, 14)], 2, 0),
    "monaco":         ([(2000, 2099, 3.337, 19)], 3, 1),
    "villeneuve":     ([(2000, 2099, 4.361, 14)], 1, 1),
    "magny_cours":    ([(2000, 2099, 4.411, 17)], 2, 0),
    "silverstone":    ([(2000, 2009, 5.141, 17), (2010, 2010, 5.901, 18), (2011, 2099, 5.891, 18)], 2, 0),
    "hockenheimring": ([(2000, 2099, 4.574, 17)], 2, 0),
    "hungaroring":    ([(2000, 2099, 4.381, 14)], 3, 0),
    "valencia":       ([(2000, 2099, 5.419, 25)], 2, 1),
    "spa":            ([(2000, 2099, 7.004, 19)], 1, 0),
    "monza":          ([(2000, 2099, 5.793, 11)], 1, 0),
    "marina_bay":     ([(2000, 2022, 5.063, 23), (2023, 2099, 4.940, 19)], 3, 1),
    "fuji":           ([(2000, 2099, 4.563, 16)], 2, 0),
    "shanghai":       ([(2000, 2099, 5.451, 16)], 2, 0),
    "interlagos":     ([(2000, 2099, 4.309, 15)], 2, 0),
    "indianapolis":   ([(2000, 2099, 4.192, 13)], 1, 0),
    "nurburgring":    ([(2000, 2099, 5.148, 15)], 2, 0),
    "imola":          ([(2000, 2006, 4.933, 17), (2007, 2099, 4.909, 19)], 2, 0),
    "suzuka":         ([(2000, 2099, 5.807, 18)], 3, 0),
    "yas_marina":     ([(2000, 2020, 5.554, 21), (2021, 2099, 5.281, 16)], 2, 0),
    "yeongam":        ([(2000, 2099, 5.615, 18)], 2, 0),
    "rodriguez":      ([(2000, 2099, 4.304, 17)], 3, 0),
    "ricard":         ([(2000, 2099, 5.842, 15)], 2, 0),
    "zandvoort":      ([(2000, 2099, 4.259, 14)], 3, 0),
    "buddh":          ([(2000, 2099, 5.125, 16)], 2, 0),
    "americas":       ([(2000, 2099, 5.513, 20)], 2, 0),
    "red_bull_ring":  ([(2000, 2099, 4.318, 10)], 2, 0),
    "sochi":          ([(2000, 2099, 5.848, 18)], 2, 1),
    "baku":           ([(2000, 2099, 6.003, 20)], 1, 1),
    "portimao":       ([(2000, 2099, 4.653, 15)], 2, 0),
    "mugello":        ([(2000, 2099, 5.245, 15)], 3, 0),
    "jeddah":         ([(2000, 2099, 6.174, 27)], 1, 1),
    "losail":         ([(2000, 2099, 5.419, 16)], 2, 0),
    "miami":          ([(2000, 2099, 5.412, 19)], 2, 1),
    "vegas":          ([(2000, 2099, 6.201, 17)], 1, 1),
}


def info_trazado(fila):
    """Trazado vigente para un (circuito, año): id, longitud, curvas, carga aerodinámica y si es callejero."""
    if fila["gran_premio"] == "Sakhir Grand Prix":           # 2020, trazado exterior de Bahrein
        return pd.Series({"trazado": "bahrain_outer", "longitud_km": 3.543, "n_curvas": 11,
                          "carga_aero": 1, "callejero": 0})
    if fila["circuitRef"] not in TRAZADOS:
        return pd.Series({"trazado": np.nan, "longitud_km": np.nan, "n_curvas": np.nan,
                          "carga_aero": np.nan, "callejero": np.nan})
    periodos, carga, callejero = TRAZADOS[fila["circuitRef"]]
    for desde, hasta, largo, curvas in periodos:
        if desde <= fila["year"] <= hasta:
            return pd.Series({"trazado": f"{fila['circuitRef']}_{desde}", "longitud_km": largo,
                              "n_curvas": curvas, "carga_aero": carga, "callejero": callejero})
    raise ValueError(f"Sin trazado para {fila['circuitRef']} {fila['year']}")


def tabla_carreras(df_hist):
    """Una fila por clasificación con la información del trazado."""
    carreras = (df_hist[["raceId", "year", "round", "date", "gran_premio", "circuitRef", "alt"]]
                .drop_duplicates("raceId").sort_values("date").reset_index(drop=True))
    return pd.concat([carreras, carreras.apply(info_trazado, axis=1)], axis=1)


# ---------------------------------------------------------------------------
# Referencia de tiempo, sesiones atípicas y ritmo de temporada
# ---------------------------------------------------------------------------
def referencia_preliminar(carreras, df_hist, pole):
    """
    t_ref_prelim_s = mínimo del mejor tiempo de sesión (Q1/Q2/Q3) en las DOS ediciones anteriores del
    mismo trazado. Si no hay historia, se estima con física: longitud / velocidad media mediana de la
    temporada anterior en circuitos con la misma carga aerodinámica. Devuelve solo 2006+.
    """
    c = carreras.copy()
    mejor = df_hist.groupby("raceId")[["q1_s", "q2_s", "q3_s"]].min().min(axis=1).rename("mejor_sesion_s")
    c = c.merge(mejor, on="raceId").merge(pole.rename("pole_s"), on="raceId", how="left")

    g = c.groupby("trazado")["mejor_sesion_s"]
    c["t_ref_prelim_s"] = pd.concat([g.shift(1), g.shift(2)], axis=1).min(axis=1)

    c["vel_media_kmh"] = c["longitud_km"] / c["mejor_sesion_s"] * 3600
    vel = c.groupby(["year", "carga_aero"])["vel_media_kmh"].median()
    sin_ref = c["t_ref_prelim_s"].isna()
    c["ref_estimada"] = sin_ref.astype(int)
    c.loc[sin_ref, "t_ref_prelim_s"] = c[sin_ref].apply(
        lambda f: f["longitud_km"] / vel.get((f["year"] - 1, f["carga_aero"]), np.nan) * 3600, axis=1)
    return c[c["year"] >= ANIO_INICIO].reset_index(drop=True)


def ritmo_causal(ratios, umbral=UMBRAL_RITMO):
    """Para cada carrera: mediana de los ratios aceptados ANTES de ella (1.0 si no hay ninguno).
    Ignora poles con lluvia (ratio > umbral x ritmo acumulado). Solo usa el pasado."""
    aceptados, salida = [], []
    for r in ratios:
        ritmo = np.median(aceptados) if aceptados else 1.0
        salida.append(ritmo)                       # se guarda ANTES de mirar la carrera actual
        if not np.isnan(r) and r / ritmo <= (umbral if aceptados else 1.10):
            aceptados.append(r)
    return pd.Series(salida, index=ratios.index)


def atipicas_referencia_ritmo(c):
    """
    1) Marca sesiones atípicas (probable lluvia) con la referencia preliminar.
    2) t_ref_s final = pole de la última edición SECA del mismo trazado (shift + ffill).
    3) ritmo_temporada = mediana causal de pole/t_ref en las carreras previas del año.
    4) t_esperado_s = t_ref_s * ritmo_temporada.
    """
    c = c.copy()
    ratio_prelim = c["pole_s"] / c["t_ref_prelim_s"]
    mediana_anual = ratio_prelim.groupby(c["year"]).transform("median")
    umbral = np.where(c["ref_estimada"] == 1, UMBRAL_ATIPICA_ESTIMADA, UMBRAL_ATIPICA)
    c["sesion_atipica"] = ((ratio_prelim / mediana_anual) > umbral).astype(int)

    seca = c["sesion_atipica"] == 0
    c["t_ref_s"] = c["pole_s"].where(seca).groupby(c["trazado"]).transform(lambda s: s.shift(1).ffill())
    anio_ref = c["year"].where(seca).groupby(c["trazado"]).transform(lambda s: s.shift(1).ffill())
    sin = c["t_ref_s"].isna()
    c.loc[sin, "t_ref_s"] = c.loc[sin, "t_ref_prelim_s"]
    c["anios_desde_ref"] = (c["year"] - anio_ref).fillna(0)

    c["ratio_pole"] = c["pole_s"] / c["t_ref_s"]
    c["ritmo_temporada"] = c.groupby("year")["ratio_pole"].transform(ritmo_causal)
    c["t_esperado_s"] = c["t_ref_s"] * c["ritmo_temporada"]
    return c


def variables_fisicas(c):
    """Variables físicas y de reglamento del circuito/temporada."""
    c = c.copy()
    c["curvas_por_km"] = c["n_curvas"] / c["longitud_km"]
    c["densidad_aire"] = np.exp(-c["alt"].clip(lower=0) / 8500)       # atmósfera estándar
    c["vel_ref_kmh"] = c["longitud_km"] / c["t_ref_s"] * 3600
    c["era"] = pd.cut(c["year"], bins=[2005, 2008, 2013, 2016, 2021, 2099],
                      labels=["2006-08 V8", "2009-13", "2014-16 hibrido", "2017-21 anchos", "2022+ efecto suelo"]
                      ).astype(str)
    c["combustible_q3"] = (c["year"] <= 2009).astype(int)               # Q3 con combustible de carrera
    c["cambio_reglamento"] = c["year"].isin(ANIOS_CAMBIO_REGLAMENTO).astype(int)
    return c


# ---------------------------------------------------------------------------
# Escuderías: linaje (mismo equipo con distinto nombre)
# ---------------------------------------------------------------------------
LINAJE = {
    "mclaren": "mclaren", "ferrari": "ferrari", "williams": "williams", "haas": "haas",
    "red_bull": "red_bull", "jaguar": "red_bull",
    "bar": "mercedes", "honda": "mercedes", "brawn": "mercedes", "mercedes": "mercedes",
    "renault": "alpine", "lotus_f1": "alpine", "alpine": "alpine",
    "minardi": "rb", "toro_rosso": "rb", "alphatauri": "rb", "rb": "rb",
    "jordan": "aston_martin", "mf1": "aston_martin", "spyker_mf1": "aston_martin", "spyker": "aston_martin",
    "force_india": "aston_martin", "racing_point": "aston_martin", "aston_martin": "aston_martin",
    "sauber": "sauber", "bmw_sauber": "sauber", "alfa": "sauber",
    "toyota": "toyota", "super_aguri": "super_aguri",
    "lotus_racing": "caterham", "caterham": "caterham",
    "virgin": "manor", "marussia": "manor", "manor": "manor", "hrt": "hrt",
}


# ---------------------------------------------------------------------------
# Limpieza de vueltas y variables de forma
# ---------------------------------------------------------------------------
def gap_y_vueltas_no_representativas(q3, carreras):
    """Añade pole, sesión atípica y gap a la pole; separa vueltas >7 % de la pole en sesiones secas."""
    q = q3.merge(carreras[["raceId", "pole_s", "sesion_atipica"]], on="raceId")
    q["gap_pole_pct"] = (q["q3_s"] / q["pole_s"] - 1) * 100
    no_repr = (q["gap_pole_pct"] > UMBRAL_VUELTA_PCT) & (q["sesion_atipica"] == 0)
    return q[~no_repr].copy(), q[no_repr].copy()


def _media_previa(serie, grupos, ventana=None):
    """Promedio de valores ANTERIORES dentro de cada grupo (shift(1) => sin fuga)."""
    if ventana:
        return serie.groupby(grupos).transform(lambda s: s.shift(1).rolling(ventana, min_periods=1).mean())
    return serie.groupby(grupos).transform(lambda s: s.shift(1).expanding().mean())


def variables_forma(q3, df_hist, ventana=5):
    """Forma reciente de piloto y escudería calculada solo con clasificaciones anteriores."""
    h = df_hist.sort_values(["date", "position"]).copy()
    h["pil_pos_ult5"] = _media_previa(h["position"], h["driverId"], ventana)
    h["pil_experiencia"] = h.groupby("driverId").cumcount()
    h["pil_pos_circuito"] = _media_previa(h["position"], [h["driverId"], h["circuitRef"]])

    esc = h.groupby(["raceId", "date", "linaje"])["position"].mean().reset_index().sort_values("date")
    esc["esc_pos_ult5"] = _media_previa(esc["position"], esc["linaje"], ventana)

    q = q3.sort_values(["date", "q3_s"]).reset_index(drop=True)
    gap_seco = q["gap_pole_pct"].where(q["sesion_atipica"] == 0)
    q["pil_gap_q3_ult5"] = _media_previa(gap_seco, q["driverId"], ventana)
    eg = (q.assign(gap_seco=gap_seco).groupby(["raceId", "date", "linaje"])["gap_seco"].mean()
          .reset_index().sort_values("date"))
    eg["esc_gap_q3_ult5"] = _media_previa(eg["gap_seco"], eg["linaje"], ventana)

    return (q.merge(h[["raceId", "driverId", "pil_pos_ult5", "pil_experiencia", "pil_pos_circuito"]],
                    on=["raceId", "driverId"])
             .merge(esc[["raceId", "linaje", "esc_pos_ult5"]], on=["raceId", "linaje"])
             .merge(eg[["raceId", "linaje", "esc_gap_q3_ult5"]], on=["raceId", "linaje"]))


def campeonato_previo(standings, races, clave, nombre):
    """Posición en el campeonato ANTES de cada carrera (la de la carrera anterior en orden cronológico)."""
    orden = races[["raceId", "date"]].assign(date=lambda d: pd.to_datetime(d["date"]))
    t = standings.merge(orden, on="raceId").sort_values("date")
    t[nombre] = t.groupby(clave)["position"].shift(1)
    return t[["raceId", clave, nombre]]


def variables_q2(q3, df):
    """Variables del escenario «en vivo» (información disponible justo antes de la Q3)."""
    q = q3.merge(df.groupby("raceId")["q2_s"].min().rename("q2_mejor_s"), on="raceId")
    q["ratio_q3_q2"] = q["q3_s"] / q["q2_s"]
    q["q2_gap_pct"] = (q["q2_s"] / q["q2_mejor_s"] - 1) * 100
    q["q2_mejor_ratio"] = q["q2_mejor_s"] / q["t_esperado_s"]
    return q
