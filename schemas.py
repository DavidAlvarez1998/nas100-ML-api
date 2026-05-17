from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime


class PredictRequest(BaseModel):
    dist_ema20:  float = Field(default=-0.002, description="Distancia relativa a EMA20")
    dist_ema50:  float = Field(default=-0.002, description="Distancia relativa a EMA50")
    dist_ema200: float = Field(default=-0.001, description="Distancia relativa a EMA200")
    rsi_14:      float = Field(default=45.0,   description="RSI de 14 periodos (0-100)")
    bb_posicion: float = Field(default=0.35,   description="Posicion en Bollinger Bands (0-1)")
    caida_5:     float = Field(default=-0.002, description="Caida acumulada 5 velas")
    caida_10:    float = Field(default=-0.003, description="Caida acumulada 10 velas")
    macd:        float = Field(default=0.0,    description="Valor MACD")
    macd_signal: float = Field(default=0.0,    description="Señal MACD")
    vol_relativo: float = Field(default=1.0,   description="Volumen relativo a media 20")


class PredictResponse(BaseModel):
    probabilidad:        float
    senal:               int
    precio_en_descuento: bool
    senal_final:         bool
    threshold:           float
    condiciones: dict


class BacktestParams(BaseModel):
    capital_inicial:        float = Field(default=10000, ge=1000)
    tp_normal:              float = Field(default=0.03,  ge=0.005, le=0.20)
    caida_reentrada:        float = Field(default=0.15,  ge=0.05,  le=0.50)
    multiplicador_reentrada: float = Field(default=2.5,  ge=1.0,   le=10.0)
    riesgo_caida:           float = Field(default=0.15,  ge=0.01,  le=0.50)
    utilidad_ciclo_pct:     float = Field(default=0.01,  ge=0.001, le=0.10)
    valor_por_punto:        float = Field(default=20.0,  ge=1.0)
    usar_dataset_completo:  bool  = Field(default=False, description="Usar dataset completo 2019-2025")


class Ciclo(BaseModel):
    id:               int
    fecha_entrada:    str
    precio_entrada:   float
    lote_1:           float
    fecha_reentrada:  Optional[str]
    precio_reentrada: Optional[float]
    lote_2:           float
    fecha_salida:     str
    precio_salida:    float
    resultado:        str
    hubo_reentrada:   bool
    pnl_total:        float
    capital_despues:  float
    velas_en_ciclo:   int
    probabilidad:     float


class BacktestResumen(BaseModel):
    capital_inicial:     float
    capital_final:       float
    rendimiento_pct:     float
    pnl_total:           float
    pnl_promedio:        float
    capital_minimo:      float
    total_ciclos:        int
    tp_normales:         int
    con_reentrada:       int
    ciclos_abiertos:     int
    win_rate_pct:        float
    parametros:          dict


class BacktestResponse(BaseModel):
    ciclos:  list[Ciclo]
    resumen: BacktestResumen


class ModelInfo(BaseModel):
    modelo:       str
    threshold:    float
    features:     list[str]
    total_velas:  int
    train_size:   int
    test_size:    int
    total_senales: int


class ChatMessage(BaseModel):
    role:    str  # "user" | "assistant"
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]


class ChatResponse(BaseModel):
    reply: str
