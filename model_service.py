"""
Carga el modelo, computa features y genera predicciones sobre el dataset de prueba.
Todo el pipeline pesado se ejecuta una sola vez en el startup del servidor.
"""
import json
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib

# ── Rutas ─────────────────────────────────────────────────────────────────────
BASE        = os.path.dirname(__file__)
CSV_PATH    = os.path.join(BASE, "artifacts", "NAS100_M15_2019_2025.csv")
MODEL_PATH  = os.path.join(BASE, "artifacts", "modelo_compra_nas100.joblib")
META_PATH   = os.path.join(BASE, "artifacts", "metadata_modelo.json")

# ── Parámetros del modelo ──────────────────────────────────────────────────────
TP_NORMAL        = 0.03
HORIZONTE_TARGET = 240
THRESHOLD_FINAL  = 0.30
FILTRO_EMA50     = -0.0015

FEATURES = [
    "open", "high", "low", "close", "tickvol",
    "retorno_1", "retorno_3", "retorno_5", "retorno_10", "retorno_20",
    "rango", "cuerpo", "cuerpo_abs", "mecha_superior", "mecha_inferior",
    "ema_20", "ema_50", "ema_200",
    "dist_ema20", "dist_ema50", "dist_ema200",
    "vol_relativo", "rsi_14", "atr_14", "bb_posicion",
    "macd", "macd_signal", "macd_hist",
    "caida_5", "caida_10", "precio_en_descuento",
]


def _build_features(df: pd.DataFrame) -> pd.DataFrame:
    for n in [1, 3, 5, 10, 20]:
        df[f"retorno_{n}"] = df["close"].pct_change(n)

    df["rango"]         = df["high"] - df["low"]
    df["cuerpo"]        = df["close"] - df["open"]
    df["cuerpo_abs"]    = df["cuerpo"].abs()
    df["mecha_superior"]= df["high"] - df[["open", "close"]].max(axis=1)
    df["mecha_inferior"]= df[["open", "close"]].min(axis=1) - df["low"]

    for span in [20, 50, 200]:
        df[f"ema_{span}"]   = df["close"].ewm(span=span, adjust=False).mean()
        df[f"dist_ema{span}"] = (df["close"] - df[f"ema_{span}"]) / df[f"ema_{span}"]

    df["vol_media_20"] = df["tickvol"].rolling(20).mean()
    df["vol_relativo"] = df["tickvol"] / df["vol_media_20"]

    delta  = df["close"].diff()
    gan    = delta.where(delta > 0, 0)
    per    = -delta.where(delta < 0, 0)
    rs     = gan.rolling(14).mean() / per.rolling(14).mean()
    df["rsi_14"] = 100 - (100 / (1 + rs))

    df["hl"]   = df["high"] - df["low"]
    df["hcp"]  = (df["high"] - df["close"].shift(1)).abs()
    df["lcp"]  = (df["low"]  - df["close"].shift(1)).abs()
    df["true_range"] = df[["hl", "hcp", "lcp"]].max(axis=1)
    df["atr_14"]     = df["true_range"].rolling(14).mean()

    df["bb_media"]  = df["close"].rolling(20).mean()
    df["bb_std"]    = df["close"].rolling(20).std()
    df["bb_upper"]  = df["bb_media"] + 2 * df["bb_std"]
    df["bb_lower"]  = df["bb_media"] - 2 * df["bb_std"]
    df["bb_posicion"] = (df["close"] - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"])

    df["ema_12"]     = df["close"].ewm(span=12, adjust=False).mean()
    df["ema_26"]     = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"]       = df["ema_12"] - df["ema_26"]
    df["macd_signal"]= df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"]  = df["macd"] - df["macd_signal"]

    df["caida_5"]  = (df["close"] - df["close"].shift(5))  / df["close"].shift(5)
    df["caida_10"] = (df["close"] - df["close"].shift(10)) / df["close"].shift(10)

    df["precio_en_descuento"] = np.where(
        (df["dist_ema20"] < -0.003)
        | (df["rsi_14"] < 40)
        | (df["bb_posicion"] < 0.25)
        | (df["caida_5"] < -0.004),
        1, 0,
    )
    return df


def load_state() -> dict:
    """Carga CSV → features → modelo → predicciones. Devuelve estado del servidor."""
    print("[startup] Cargando CSV...")
    df = pd.read_csv(CSV_PATH)
    df.columns = [c.strip().lower() for c in df.columns]
    df["datetime"] = pd.to_datetime(df["datetime"])
    for col in ["open", "high", "low", "close", "tickvol"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "tickvol" not in df.columns and "vol" in df.columns:
        df["tickvol"] = df["vol"]
    df = df.dropna(subset=["datetime", "open", "high", "low", "close"]).copy()
    df = df.sort_values("datetime").reset_index(drop=True)
    print(f"[startup] {len(df):,} filas cargadas.")

    print("[startup] Calculando features...")
    df = _build_features(df)

    # Variable objetivo (para referencia, no para predecir)
    df["max_futuro"]           = df["high"].rolling(HORIZONTE_TARGET).max().shift(-HORIZONTE_TARGET)
    df["rendimiento_futuro_max"] = (df["max_futuro"] - df["close"]) / df["close"]
    df["alcanza_tp"]           = np.where(df["rendimiento_futuro_max"] >= TP_NORMAL, 1, 0)
    df["target_compra"]        = np.where(
        (df["precio_en_descuento"] == 1) & (df["alcanza_tp"] == 1), 1, 0
    )

    df_modelo = df.dropna(subset=FEATURES + ["target_compra"]).copy()

    # Split temporal 80/20
    corte    = int(len(df_modelo) * 0.80)
    df_test  = df_modelo.iloc[corte:].copy()

    print("[startup] Cargando modelo...")
    modelo = joblib.load(MODEL_PATH)

    print("[startup] Generando predicciones sobre test set...")
    X_test = df_test[FEATURES]
    df_test["probabilidad_compra"] = modelo.predict_proba(X_test)[:, 1]
    df_test["senal_compra"]        = np.where(df_test["probabilidad_compra"] >= THRESHOLD_FINAL, 1, 0)
    df_test["senal_compra_final"]  = np.where(
        (df_test["senal_compra"] == 1) & (df_test["dist_ema50"] < FILTRO_EMA50), 1, 0
    )
    if df_test["senal_compra_final"].sum() == 0:
        df_test["senal_compra_final"] = df_test["senal_compra"]

    # Medianas del test set para defaults del endpoint /predict
    medianas = X_test.median().to_dict()

    total_senales = int(df_test["senal_compra_final"].sum())
    print(f"[startup] Listo. Test size: {len(df_test):,} | Señales: {total_senales}")

    print("[startup] Generando predicciones sobre dataset completo...")
    X_full = df_modelo[FEATURES]
    df_modelo["probabilidad_compra"] = modelo.predict_proba(X_full)[:, 1]
    df_modelo["senal_compra"]        = np.where(df_modelo["probabilidad_compra"] >= THRESHOLD_FINAL, 1, 0)
    df_modelo["senal_compra_final"]  = np.where(
        (df_modelo["senal_compra"] == 1) & (df_modelo["dist_ema50"] < FILTRO_EMA50), 1, 0
    )
    if df_modelo["senal_compra_final"].sum() == 0:
        df_modelo["senal_compra_final"] = df_modelo["senal_compra"]

    return {
        "modelo":         modelo,
        "df_test":        df_test,
        "df_completo":    df_modelo,
        "medianas":       medianas,
        "total_velas":    len(df_modelo),
        "train_size":     corte,
        "test_size":      len(df_test),
        "total_senales":  total_senales,
        "threshold":      THRESHOLD_FINAL,
        "features":       FEATURES,
    }


def build_predict_vector(req, medianas: dict) -> pd.DataFrame:
    """Construye el vector de 31 features para predict_proba usando los inputs del usuario."""
    row = dict(medianas)  # defaults = medianas del test set

    # Sobreescribir con los valores que el usuario envió
    row["dist_ema20"]        = req.dist_ema20
    row["dist_ema50"]        = req.dist_ema50
    row["dist_ema200"]       = req.dist_ema200
    row["rsi_14"]            = req.rsi_14
    row["bb_posicion"]       = req.bb_posicion
    row["caida_5"]           = req.caida_5
    row["caida_10"]          = req.caida_10
    row["macd"]              = req.macd
    row["macd_signal"]       = req.macd_signal
    row["vol_relativo"]      = req.vol_relativo

    # Recalcular precio_en_descuento con los valores del usuario
    precio_en_descuento = int(
        (req.dist_ema20  < -0.003)
        or (req.rsi_14   < 40)
        or (req.bb_posicion < 0.25)
        or (req.caida_5  < -0.004)
    )
    row["precio_en_descuento"] = precio_en_descuento

    # Aproximar ema_20, ema_50, ema_200 a partir de close y distancias
    close_ref = row.get("close", 19000)
    row["ema_20"]  = close_ref / (1 + req.dist_ema20)
    row["ema_50"]  = close_ref / (1 + req.dist_ema50)
    row["ema_200"] = close_ref / (1 + req.dist_ema200)

    # macd_hist
    row["macd_hist"] = req.macd - req.macd_signal

    return pd.DataFrame([row])[FEATURES]
