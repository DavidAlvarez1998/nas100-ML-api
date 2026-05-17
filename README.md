# NAS100 ML API

Backend del NAS100 ML Trading Dashboard — API para detección de oportunidades de compra en NAS100.fs (M15) usando Machine Learning.

## Requisitos

- Python 3.11+
- Archivos en `../entrega/`:
  - `NAS100_M15_2019_2025.csv` — Dataset OHLCV (~154k velas)
  - `modelo_compra_nas100.joblib` — Modelo Random Forest Balanced
  - `metadata_modelo.json` — Metadatos del modelo

## Instalación

```bash
pip install -r requirements.txt
```

## Uso (desarrollo)

```bash
uvicorn main:app --reload --port 8001
```

La API arranca en `http://localhost:8001`. Documentación interactiva en `/docs`.

## Endpoints

| Método | Ruta | Descripción |
|--------|------|-------------|
| GET | `/` | Health check |
| GET | `/model-info` | Features, threshold, cantidad de señales |
| POST | `/predict` | Predicción individual desde valores de indicadores |
| POST | `/backtest` | Backtest completo sobre test set con parámetros custom |
| POST | `/backtest-upload` | Backtest sobre CSV subido por el usuario |
| GET | `/signals` | Últimas N señales del test set |
| POST | `/chat` | Chat con IA (Groq / Llama 3.3 70B) |

## Variables de entorno

| Variable | Requerida | Descripción |
|----------|-----------|-------------|
| `GROQ_API_KEY` | ✅ Sí (para chat) | API key de Groq (gratis en console.groq.com) |
| `ALLOWED_ORIGINS` | ❌ No | Orígenes CORS (por defecto `*` en desarrollo) |

## Deploy

```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port $PORT
```

## Stack

- **FastAPI** — Framework web
- **scikit-learn / imbalanced-learn** — Modelo ML
- **pandas / numpy** — Procesamiento de datos
- **Groq** — Chat con IA
