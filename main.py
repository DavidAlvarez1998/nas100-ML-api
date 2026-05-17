import io
import os
from contextlib import asynccontextmanager
from dotenv import load_dotenv

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from schemas import (
    PredictRequest, PredictResponse,
    BacktestParams, BacktestResponse,
    ModelInfo,
    ChatRequest, ChatResponse,
)
from model_service import load_state, build_predict_vector, _build_features, THRESHOLD_FINAL, FILTRO_EMA50, FEATURES
from backtest_service import run_backtest

# Cargar .env antes de cualquier os.getenv()
load_dotenv()

# ALLOWED_ORIGINS: lista separada por comas en prod, wildcard en dev
_raw_origins = os.getenv("ALLOWED_ORIGINS", "*")
ALLOWED_ORIGINS = [o.strip() for o in _raw_origins.split(",")] if _raw_origins != "*" else ["*"]

# Estado global del servidor (cargado una vez en startup)
state: dict = {}

_SYSTEM_PROMPT = """Sos un asistente experto del proyecto NAS100 ML Trading Dashboard.
Tu rol es responder preguntas sobre el proyecto y sobre los indicadores técnicos del simulador.
Respondé siempre en el mismo idioma que usa el usuario.
Sé conciso y técnico pero accesible.

== SOBRE EL PROYECTO ==
- Se analizan datos OHLCV del NAS100 (Nasdaq 100) en timeframe M15 (velas de 15 minutos).
- Dataset: 154.064 velas desde 2019 hasta 2025.
- El objetivo es detectar oportunidades de compra (long) usando Machine Learning.
- Se entrenaron 5 modelos: Logistic Regression, Random Forest, Random Forest Balanced,
  Gradient Boosting y SVM. El mejor fue Random Forest Balanced (F1=0.4749).
- El threshold de decisión es 0.30: si la probabilidad del modelo >= 0.30, hay señal de compra.
- Resultado del backtest con parámetros por defecto: capital $10.000 → $11.940,52 (+19.41%)
  en 6 ciclos cerrados, todos Take Profit normales.

== ESTRATEGIA DE TRADING ==
- Se opera con lotes dimensionados por riesgo (risk sizing).
- Take Profit normal: +3% del precio de entrada.
- Reentrada: si el precio cae -15% desde la entrada, se abre un lote 2 con 2.5x el tamaño original.
- Ciclo cerrado: cuando la ganancia acumulada del ciclo supera +1% del capital.
- Valor por punto: $20 (configurable).

== VARIABLES DEL SIMULADOR (sección "Predicción con el modelo real") ==

1. dist_ema20 — Distancia relativa al EMA de 20 períodos.
   Fórmula: (close - ema20) / ema20
   Umbral de descuento: < -0.3% (el precio está más de 0.3% por debajo de la media de 20 velas)
   Rango típico: -2% a +2%

2. rsi_14 — RSI (Relative Strength Index) de 14 períodos.
   Indica momentum: < 30 = oversold, > 70 = overbought.
   Umbral de descuento: < 40 (zona de debilidad, posible rebote)
   Rango: 0 a 100

3. bb_posicion — Posición dentro de las Bandas de Bollinger (20 períodos, 2 desviaciones).
   0 = en la banda inferior, 1 = en la banda superior, 0.5 = en el centro.
   Umbral de descuento: < 0.25 (precio cerca de la banda inferior, zona de soporte estadístico)
   Rango: 0 a 1

4. caida_5 — Caída acumulada en las últimas 5 velas.
   Fórmula: (close_actual - close_hace_5_velas) / close_hace_5_velas
   Umbral de descuento: < -0.4% (corrección de corto plazo activa)
   Rango típico: -2% a +2%

5. dist_ema50 — Distancia relativa al EMA de 50 períodos. Es el filtro principal de tendencia.
   Si dist_ema50 >= 0 (precio por encima de la media de 50), NO hay señal final aunque todo lo demás esté bien.
   El modelo requiere que dist_ema50 < FILTRO_EMA50 para confirmar la señal.
   Rango típico: -2% a +1%

6. dist_ema200 — Distancia relativa al EMA de 200 períodos. Contexto de tendencia de largo plazo.
   No es una condición directa de señal, pero el modelo lo usa como feature.
   Rango típico: -2% a +1%

7. Volumen relativo — Volumen de la vela actual dividido por el volumen promedio de las últimas 20 velas.
   1.0 = volumen normal. > 1.5 = volumen elevado (puede indicar presión compradora/vendedora).
   El modelo lo usa como feature de contexto.
   Rango: 0.1x a 5x

== SEÑAL FINAL ==
La señal de compra (senal_final=True) requiere DOS condiciones:
1. precio_en_descuento = True: al menos una de las 4 condiciones principales se cumple.
2. Probabilidad del modelo >= 0.30 (threshold).
3. dist_ema50 < FILTRO_EMA50 (el precio no está muy por encima del EMA50).

No hables de nada que no sea este proyecto. Si te preguntan otra cosa, decí amablemente que solo podés ayudar con el dashboard NAS100 ML."""


@asynccontextmanager
async def lifespan(app: FastAPI):
    state.update(load_state())
    yield
    state.clear()


app = FastAPI(
    title="NAS100 ML API",
    description="Backend para el modelo de detección de oportunidades de compra en NAS100.fs M15",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Health check ──────────────────────────────────────────────────────────────
@app.get("/", tags=["info"])
def root():
    return {"status": "ok", "model": "Random Forest Balanced", "threshold": THRESHOLD_FINAL}


# ── Info del modelo ───────────────────────────────────────────────────────────
@app.get("/model-info", response_model=ModelInfo, tags=["info"])
def model_info():
    if not state:
        raise HTTPException(503, "Modelo no cargado")
    return {
        "modelo":         "Random Forest Balanced",
        "threshold":      state["threshold"],
        "features":       state["features"],
        "total_velas":    state["total_velas"],
        "train_size":     state["train_size"],
        "test_size":      state["test_size"],
        "total_senales":  state["total_senales"],
    }


# ── Predicción de señal ───────────────────────────────────────────────────────
@app.post("/predict", response_model=PredictResponse, tags=["modelo"])
def predict(req: PredictRequest):
    if not state:
        raise HTTPException(503, "Modelo no cargado")

    X = build_predict_vector(req, state["medianas"])
    proba = float(state["modelo"].predict_proba(X)[0, 1])

    precio_en_descuento = bool(
        (req.dist_ema20  < -0.003)
        or (req.rsi_14   < 40)
        or (req.bb_posicion < 0.25)
        or (req.caida_5  < -0.004)
    )
    senal       = int(proba >= THRESHOLD_FINAL)
    senal_final = bool(senal and req.dist_ema50 < FILTRO_EMA50)

    return {
        "probabilidad":        round(proba, 4),
        "senal":               senal,
        "precio_en_descuento": precio_en_descuento,
        "senal_final":         senal_final,
        "threshold":           THRESHOLD_FINAL,
        "condiciones": {
            "dist_ema20_ok":   req.dist_ema20  < -0.003,
            "rsi_ok":          req.rsi_14      < 40,
            "bb_ok":           req.bb_posicion < 0.25,
            "caida5_ok":       req.caida_5     < -0.004,
            "filtro_ema50_ok": req.dist_ema50  < FILTRO_EMA50,
        },
    }


# ── Backtesting ───────────────────────────────────────────────────────────────
@app.post("/backtest", response_model=BacktestResponse, tags=["backtesting"])
def backtest(params: BacktestParams):
    if not state:
        raise HTTPException(503, "Modelo no cargado")

    if params.usar_dataset_completo:
        if "df_completo" not in state:
            raise HTTPException(503, "Dataset completo no disponible")
        df = state["df_completo"]
    else:
        df = state["df_test"]

    ciclos, resumen = run_backtest(df_test=df, params=params.model_dump())
    return {"ciclos": ciclos, "resumen": resumen}


# ── Backtest con CSV propio ───────────────────────────────────────────────────
_REQUIRED_COLS = {"datetime", "open", "high", "low", "close", "tickvol"}


@app.post("/backtest-upload", response_model=BacktestResponse, tags=["backtesting"])
async def backtest_upload(
    file:                    UploadFile = File(...),
    capital_inicial:         float = Form(10000),
    tp_normal:               float = Form(0.03),
    caida_reentrada:         float = Form(0.15),
    multiplicador_reentrada: float = Form(2.5),
    riesgo_caida:            float = Form(0.15),
    utilidad_ciclo_pct:      float = Form(0.01),
    valor_por_punto:         float = Form(20.0),
):
    if not state:
        raise HTTPException(503, "Modelo no cargado")

    # Extensión
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(422, "El archivo debe ser un CSV (.csv)")

    # Leer y parsear
    contents = await file.read()
    try:
        df = pd.read_csv(io.StringIO(contents.decode("utf-8")))
    except Exception as exc:
        raise HTTPException(422, f"No se pudo leer el CSV: {exc}") from exc

    # Normalizar columnas
    df.columns = [c.strip().lower() for c in df.columns]

    # Verificar columnas requeridas
    missing = _REQUIRED_COLS - set(df.columns)
    if missing:
        raise HTTPException(422, f"Columnas faltantes: {', '.join(sorted(missing))}")

    # Castear numéricos
    for col in ["open", "high", "low", "close", "tickvol"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna()
    if len(df) < 50:
        raise HTTPException(422, "CSV muy pequeño para backtesting (mínimo 50 filas válidas)")

    # Parsear datetime
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    df = df.dropna(subset=["datetime"])
    if len(df) < 50:
        raise HTTPException(422, "Columna datetime no tiene formato válido")

    df = df.sort_values("datetime").reset_index(drop=True)

    # Calcular features
    df = _build_features(df.copy())

    # Predicciones
    df_clean = df.dropna(subset=FEATURES).copy()
    X = df_clean[FEATURES]
    modelo = state["modelo"]
    df_clean["probabilidad_compra"] = modelo.predict_proba(X)[:, 1]
    df_clean["senal_compra"]        = np.where(df_clean["probabilidad_compra"] >= THRESHOLD_FINAL, 1, 0)
    df_clean["senal_compra_final"]  = np.where(
        (df_clean["senal_compra"] == 1) & (df_clean["dist_ema50"] < FILTRO_EMA50), 1, 0
    )
    if df_clean["senal_compra_final"].sum() == 0:
        df_clean["senal_compra_final"] = df_clean["senal_compra"]

    params_dict = {
        "capital_inicial":         capital_inicial,
        "tp_normal":               tp_normal,
        "caida_reentrada":         caida_reentrada,
        "multiplicador_reentrada": multiplicador_reentrada,
        "riesgo_caida":            riesgo_caida,
        "utilidad_ciclo_pct":      utilidad_ciclo_pct,
        "valor_por_punto":         valor_por_punto,
        "usar_dataset_completo":   False,
    }

    ciclos, resumen = run_backtest(df_test=df_clean, params=params_dict)
    return {"ciclos": ciclos, "resumen": resumen}


# ── Chat con IA (Groq — llama-3.3-70b) ───────────────────────────────────────
@app.post("/chat", response_model=ChatResponse, tags=["chatbot"])
def chat(req: ChatRequest):
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise HTTPException(503, "GROQ_API_KEY no configurada. Obtené una gratis en https://console.groq.com/keys")

    from groq import Groq
    client = Groq(api_key=api_key)

    messages = [{"role": "system", "content": _SYSTEM_PROMPT}]
    for m in req.messages:
        messages.append({"role": m.role, "content": m.content})

    try:
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            max_tokens=512,
        )
        return {"reply": completion.choices[0].message.content}
    except Exception as e:
        err = str(e)
        if "rate_limit" in err.lower() or "429" in err:
            raise HTTPException(429, "Límite de Groq alcanzado. Esperá un momento y volvé a intentar.")
        if "invalid_api_key" in err.lower() or "401" in err:
            raise HTTPException(401, "La API key de Groq no es válida.")
        raise HTTPException(500, f"Error del chat: {err[:200]}")


# ── Señales del test set ──────────────────────────────────────────────────────
@app.get("/signals", tags=["datos"])
def get_signals(limit: int = 100):
    """Retorna las últimas N señales detectadas en el test set."""
    if not state:
        raise HTTPException(503, "Modelo no cargado")

    df = state["df_test"]
    senales = df[df["senal_compra_final"] == 1][[
        "datetime", "close", "probabilidad_compra",
        "dist_ema50", "rsi_14", "bb_posicion", "precio_en_descuento"
    ]].tail(limit).copy()

    senales["datetime"] = senales["datetime"].astype(str)
    return senales.to_dict(orient="records")
