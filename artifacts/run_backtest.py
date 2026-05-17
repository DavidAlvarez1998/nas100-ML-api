import os
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import json

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import RandomOverSampler

RUTA_DATOS = r'C:\Users\adjua\Downloads\xxxx\modelo ml\NAS100_M15_2019_2025.csv'
SALIDA = r'C:\Users\adjua\Downloads\xxxx\modelo ml'

TP_NORMAL = 0.03
HORIZONTE_TARGET = 240
CAPITAL_INICIAL = 10000
CAIDA_REENTRADA = 0.15
UTILIDAD_CICLO_PCT = 0.01
MULTIPLICADOR_REENTRADA = 2.5
RIESGO_CAIDA = 0.15
VALOR_POR_PUNTO_POR_LOTE = 20

# ── 1. Carga ──────────────────────────────────────────────────────────────────
print("Cargando datos...")
df = pd.read_csv(RUTA_DATOS)
df.columns = [c.strip().lower() for c in df.columns]

if 'datetime' in df.columns:
    df['datetime'] = pd.to_datetime(df['datetime'])
elif 'date' in df.columns and 'time' in df.columns:
    df['datetime'] = pd.to_datetime(df['date'].astype(str) + ' ' + df['time'].astype(str))

for col in ['open', 'high', 'low', 'close', 'tickvol', 'vol', 'spread']:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

if 'tickvol' not in df.columns and 'vol' in df.columns:
    df['tickvol'] = df['vol']

df = df.dropna(subset=['datetime', 'open', 'high', 'low', 'close']).copy()
df = df.sort_values('datetime').reset_index(drop=True)
print(f"  Filas cargadas: {len(df):,}  |  {df['datetime'].min()} a {df['datetime'].max()}")

# ── 2. Features ───────────────────────────────────────────────────────────────
print("Calculando features...")
for n in [1, 3, 5, 10, 20]:
    df[f'retorno_{n}'] = df['close'].pct_change(n)

df['rango'] = df['high'] - df['low']
df['cuerpo'] = df['close'] - df['open']
df['cuerpo_abs'] = df['cuerpo'].abs()
df['mecha_superior'] = df['high'] - df[['open', 'close']].max(axis=1)
df['mecha_inferior'] = df[['open', 'close']].min(axis=1) - df['low']

for span in [20, 50, 200]:
    df[f'ema_{span}'] = df['close'].ewm(span=span, adjust=False).mean()
    df[f'dist_ema{span}'] = (df['close'] - df[f'ema_{span}']) / df[f'ema_{span}']

df['vol_media_20'] = df['tickvol'].rolling(20).mean()
df['vol_relativo'] = df['tickvol'] / df['vol_media_20']

delta = df['close'].diff()
ganancia = delta.where(delta > 0, 0)
perdida = -delta.where(delta < 0, 0)
rs = ganancia.rolling(14).mean() / perdida.rolling(14).mean()
df['rsi_14'] = 100 - (100 / (1 + rs))

df['high_low'] = df['high'] - df['low']
df['high_close_prev'] = (df['high'] - df['close'].shift(1)).abs()
df['low_close_prev'] = (df['low'] - df['close'].shift(1)).abs()
df['true_range'] = df[['high_low', 'high_close_prev', 'low_close_prev']].max(axis=1)
df['atr_14'] = df['true_range'].rolling(14).mean()

df['bb_media'] = df['close'].rolling(20).mean()
df['bb_std'] = df['close'].rolling(20).std()
df['bb_upper'] = df['bb_media'] + 2 * df['bb_std']
df['bb_lower'] = df['bb_media'] - 2 * df['bb_std']
df['bb_posicion'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])

df['ema_12'] = df['close'].ewm(span=12, adjust=False).mean()
df['ema_26'] = df['close'].ewm(span=26, adjust=False).mean()
df['macd'] = df['ema_12'] - df['ema_26']
df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
df['macd_hist'] = df['macd'] - df['macd_signal']

df['caida_5'] = (df['close'] - df['close'].shift(5)) / df['close'].shift(5)
df['caida_10'] = (df['close'] - df['close'].shift(10)) / df['close'].shift(10)

df['precio_en_descuento'] = np.where(
    (df['dist_ema20'] < -0.003) | (df['rsi_14'] < 40) |
    (df['bb_posicion'] < 0.25) | (df['caida_5'] < -0.004),
    1, 0
)

# ── 3. Variable objetivo ──────────────────────────────────────────────────────
print("Construyendo variable objetivo...")
df['max_futuro'] = df['high'].rolling(HORIZONTE_TARGET).max().shift(-HORIZONTE_TARGET)
df['rendimiento_futuro_max'] = (df['max_futuro'] - df['close']) / df['close']
df['alcanza_tp'] = np.where(df['rendimiento_futuro_max'] >= TP_NORMAL, 1, 0)
df['target_compra'] = np.where(
    (df['precio_en_descuento'] == 1) & (df['alcanza_tp'] == 1), 1, 0
)
print(f"  target_compra: {df['target_compra'].value_counts().to_dict()}")

# ── 4. Dataset ML ─────────────────────────────────────────────────────────────
features = [
    'open', 'high', 'low', 'close', 'tickvol',
    'retorno_1', 'retorno_3', 'retorno_5', 'retorno_10', 'retorno_20',
    'rango', 'cuerpo', 'cuerpo_abs', 'mecha_superior', 'mecha_inferior',
    'ema_20', 'ema_50', 'ema_200',
    'dist_ema20', 'dist_ema50', 'dist_ema200',
    'vol_relativo', 'rsi_14', 'atr_14', 'bb_posicion',
    'macd', 'macd_signal', 'macd_hist',
    'caida_5', 'caida_10', 'precio_en_descuento'
]
features = [c for c in features if c in df.columns]
df_modelo = df.dropna(subset=features + ['target_compra']).copy()
X = df_modelo[features]
y = df_modelo['target_compra']

# ── 5. Train/test split temporal ──────────────────────────────────────────────
punto_corte = int(len(df_modelo) * 0.80)
X_train, X_test = X.iloc[:punto_corte], X.iloc[punto_corte:]
y_train, y_test = y.iloc[:punto_corte], y.iloc[punto_corte:]
df_test = df_modelo.iloc[punto_corte:].copy()

ros = RandomOverSampler(random_state=42)
X_train_ros, y_train_ros = ros.fit_resample(X_train, y_train)

# ── 6. Modelos ────────────────────────────────────────────────────────────────
modelos = {
    'Decision Tree': DecisionTreeClassifier(max_depth=6, random_state=42),
    'Random Forest Balanced': RandomForestClassifier(
        n_estimators=120, max_depth=8, class_weight='balanced', random_state=42, n_jobs=-1),
    'Extra Trees Balanced': ExtraTreesClassifier(
        n_estimators=120, max_depth=8, class_weight='balanced', random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingClassifier(
        n_estimators=120, learning_rate=0.05, max_depth=3, random_state=42),
    'Logistic Regression': Pipeline([
        ('scaler', StandardScaler()),
        ('modelo', LogisticRegression(max_iter=3000, random_state=42))
    ])
}

thresholds = [0.01, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60]

resultados = []
predicciones_guardadas = {}
probabilidades_guardadas = {}
modelos_entrenados = {}

print("\nEntrenando modelos...")
for nombre, modelo in modelos.items():
    print(f"  a {nombre}")
    modelo.fit(X_train_ros, y_train_ros)
    modelos_entrenados[nombre] = modelo
    proba = modelo.predict_proba(X_test)[:, 1]

    for th in thresholds:
        pred = np.where(proba >= th, 1, 0)
        exp = f'{nombre} + random_oversampling | threshold {th}'
        resultados.append({
            'experimento': exp,
            'modelo': nombre,
            'threshold': th,
            'accuracy': accuracy_score(y_test, pred),
            'precision_compra': precision_score(y_test, pred, zero_division=0),
            'recall_compra': recall_score(y_test, pred, zero_division=0),
            'f1_compra': f1_score(y_test, pred, zero_division=0),
            'predicciones_compra': int(pred.sum())
        })
        predicciones_guardadas[exp] = pred
        probabilidades_guardadas[exp] = proba

resultados_df = pd.DataFrame(resultados)
resultados_validos = resultados_df[resultados_df['predicciones_compra'] > 0].copy()
resultados_validos = resultados_validos.sort_values(
    by=['f1_compra', 'precision_compra'], ascending=False
)

# ── 7. Mejor modelo ───────────────────────────────────────────────────────────
mejor = resultados_validos.iloc[0]
mejor_experimento = mejor['experimento']
mejor_modelo_nombre = mejor['modelo']
THRESHOLD_FINAL = float(mejor['threshold'])
mejor_proba = probabilidades_guardadas[mejor_experimento]
mejor_modelo = modelos_entrenados[mejor_modelo_nombre]

print(f"\n{'='*60}")
print(f"MEJOR MODELO: {mejor_modelo_nombre}")
print(f"THRESHOLD:    {THRESHOLD_FINAL}")
print(f"F1 compra:    {mejor['f1_compra']:.4f}")
print(f"Precision:    {mejor['precision_compra']:.4f}")
print(f"Recall:       {mejor['recall_compra']:.4f}")
print(f"Señales:      {mejor['predicciones_compra']}")
print('='*60)

mejor_pred = predicciones_guardadas[mejor_experimento]
print("\nReporte de clasificación:")
print(classification_report(y_test, mejor_pred, target_names=['No compra', 'Compra'], zero_division=0))

# ── 8. Señales finales ────────────────────────────────────────────────────────
df_test['probabilidad_compra'] = mejor_proba
df_test['senal_compra'] = np.where(df_test['probabilidad_compra'] >= THRESHOLD_FINAL, 1, 0)
df_test['senal_compra_final'] = np.where(
    (df_test['senal_compra'] == 1) & (df_test['dist_ema50'] < -0.0015), 1, 0
)
if df_test['senal_compra_final'].sum() == 0:
    print("Filtro EMA50 dejó 0 señales. Usando señal base.")
    df_test['senal_compra_final'] = df_test['senal_compra']

print(f"\nSeñales base:   {df_test['senal_compra'].sum()}")
print(f"Señales finales: {df_test['senal_compra_final'].sum()}")

# ── 9. Backtesting ────────────────────────────────────────────────────────────
def calcular_lote(capital, precio_entrada, riesgo_pct, caida_pct, vpp):
    perdida_max = capital * riesgo_pct
    puntos_caida = precio_entrada * caida_pct
    perdida_1_lote = puntos_caida * vpp
    return perdida_max / perdida_1_lote if perdida_1_lote > 0 else 0

def backtest(df_data):
    ciclos = []
    capital = CAPITAL_INICIAL
    i = 0

    while i < len(df_data):
        fila = df_data.iloc[i]

        if fila['senal_compra_final'] == 1:
            fecha_e1 = fila['datetime']
            precio_e1 = fila['close']
            lote_1 = calcular_lote(capital, precio_e1, RIESGO_CAIDA, CAIDA_REENTRADA, VALOR_POR_PUNTO_POR_LOTE)
            tp_precio = precio_e1 * (1 + TP_NORMAL)
            precio_reentrada_obj = precio_e1 * (1 - CAIDA_REENTRADA)
            ciclo_cerrado = False

            for j in range(i + 1, len(df_data)):
                fut = df_data.iloc[j]
                toca_tp = fut['high'] >= tp_precio
                toca_ree = fut['low'] <= precio_reentrada_obj

                # Conservador: si ambas en la misma vela, asumimos caída primero
                if toca_tp and toca_ree:
                    toca_tp = False

                if toca_tp:
                    pnl = (tp_precio - precio_e1) * VALOR_POR_PUNTO_POR_LOTE * lote_1
                    capital += pnl
                    ciclos.append({
                        'fecha_entrada_1': fecha_e1,
                        'precio_entrada_1': precio_e1,
                        'lote_1': round(lote_1, 4),
                        'fecha_reentrada': None,
                        'precio_reentrada': None,
                        'lote_2': 0,
                        'fecha_salida': fut['datetime'],
                        'precio_salida': round(tp_precio, 2),
                        'resultado': 'TP_NORMAL',
                        'hubo_reentrada': False,
                        'pnl_total': round(pnl, 2),
                        'capital_despues': round(capital, 2),
                        'velas_en_ciclo': j - i,
                        'probabilidad_compra': round(fila['probabilidad_compra'], 4)
                    })
                    i = j
                    ciclo_cerrado = True
                    break

                if toca_ree:
                    fecha_ree = fut['datetime']
                    precio_ree = precio_reentrada_obj
                    lote_2 = lote_1 * MULTIPLICADOR_REENTRADA
                    util_obj = capital * UTILIDAD_CICLO_PCT

                    for k in range(j + 1, len(df_data)):
                        rec = df_data.iloc[k]
                        pnl_1 = (rec['high'] - precio_e1) * VALOR_POR_PUNTO_POR_LOTE * lote_1
                        pnl_2 = (rec['high'] - precio_ree) * VALOR_POR_PUNTO_POR_LOTE * lote_2

                        if pnl_1 + pnl_2 >= util_obj:
                            num = (util_obj
                                   + precio_e1 * VALOR_POR_PUNTO_POR_LOTE * lote_1
                                   + precio_ree * VALOR_POR_PUNTO_POR_LOTE * lote_2)
                            den = VALOR_POR_PUNTO_POR_LOTE * (lote_1 + lote_2)
                            precio_salida = num / den
                            pnl_f1 = (precio_salida - precio_e1) * VALOR_POR_PUNTO_POR_LOTE * lote_1
                            pnl_f2 = (precio_salida - precio_ree) * VALOR_POR_PUNTO_POR_LOTE * lote_2
                            pnl_final = pnl_f1 + pnl_f2
                            capital += pnl_final
                            ciclos.append({
                                'fecha_entrada_1': fecha_e1,
                                'precio_entrada_1': precio_e1,
                                'lote_1': round(lote_1, 4),
                                'fecha_reentrada': fecha_ree,
                                'precio_reentrada': round(precio_ree, 2),
                                'lote_2': round(lote_2, 4),
                                'fecha_salida': rec['datetime'],
                                'precio_salida': round(precio_salida, 2),
                                'resultado': 'CIERRE_CICLO_CON_UTILIDAD',
                                'hubo_reentrada': True,
                                'pnl_total': round(pnl_final, 2),
                                'capital_despues': round(capital, 2),
                                'velas_en_ciclo': k - i,
                                'probabilidad_compra': round(fila['probabilidad_compra'], 4)
                            })
                            i = k
                            ciclo_cerrado = True
                            break

                    if not ciclo_cerrado:
                        ultima = df_data.iloc[-1]
                        pnl_1 = (ultima['close'] - precio_e1) * VALOR_POR_PUNTO_POR_LOTE * lote_1
                        pnl_2 = (ultima['close'] - precio_ree) * VALOR_POR_PUNTO_POR_LOTE * lote_2
                        ciclos.append({
                            'fecha_entrada_1': fecha_e1,
                            'precio_entrada_1': precio_e1,
                            'lote_1': round(lote_1, 4),
                            'fecha_reentrada': fecha_ree,
                            'precio_reentrada': round(precio_ree, 2),
                            'lote_2': round(lote_2, 4),
                            'fecha_salida': ultima['datetime'],
                            'precio_salida': round(ultima['close'], 2),
                            'resultado': 'CICLO_ABIERTO_FIN_DATA',
                            'hubo_reentrada': True,
                            'pnl_total': round(pnl_1 + pnl_2, 2),
                            'capital_despues': round(capital + pnl_1 + pnl_2, 2),
                            'velas_en_ciclo': len(df_data) - 1 - i,
                            'probabilidad_compra': round(fila['probabilidad_compra'], 4)
                        })
                        i = len(df_data) - 1
                        ciclo_cerrado = True
                    break

            if not ciclo_cerrado:
                ultima = df_data.iloc[-1]
                pnl = (ultima['close'] - precio_e1) * VALOR_POR_PUNTO_POR_LOTE * lote_1
                ciclos.append({
                    'fecha_entrada_1': fecha_e1,
                    'precio_entrada_1': precio_e1,
                    'lote_1': round(lote_1, 4),
                    'fecha_reentrada': None,
                    'precio_reentrada': None,
                    'lote_2': 0,
                    'fecha_salida': ultima['datetime'],
                    'precio_salida': round(ultima['close'], 2),
                    'resultado': 'ABIERTA_FIN_DATA',
                    'hubo_reentrada': False,
                    'pnl_total': round(pnl, 2),
                    'capital_despues': round(capital + pnl, 2),
                    'velas_en_ciclo': len(df_data) - 1 - i,
                    'probabilidad_compra': round(fila['probabilidad_compra'], 4)
                })
                i = len(df_data) - 1

        i += 1

    return pd.DataFrame(ciclos)

print("\nEjecutando backtesting...")
ciclos = backtest(df_test.copy())
print(f"  Ciclos totales: {len(ciclos)}")

# ── 10. Resumen ───────────────────────────────────────────────────────────────
if len(ciclos) > 0:
    capital_final = ciclos['capital_despues'].iloc[-1]
    tp_normales = (ciclos['resultado'] == 'TP_NORMAL').sum()
    con_reentrada = ciclos['hubo_reentrada'].sum()
    abiertos = ciclos['resultado'].isin(['CICLO_ABIERTO_FIN_DATA', 'ABIERTA_FIN_DATA']).sum()
    pnl_total = ciclos['pnl_total'].sum()

    print(f"\n{'='*60}")
    print("RESUMEN DEL BACKTESTING")
    print('='*60)
    print(f"Capital inicial:          ${CAPITAL_INICIAL:,.2f}")
    print(f"Capital final:            ${capital_final:,.2f}")
    print(f"Rendimiento total:        {((capital_final - CAPITAL_INICIAL) / CAPITAL_INICIAL) * 100:.2f}%")
    print(f"PnL total:                ${pnl_total:,.2f}")
    print(f"PnL promedio por ciclo:   ${ciclos['pnl_total'].mean():,.2f}")
    print(f"Capital mínimo:           ${ciclos['capital_despues'].min():,.2f}")
    print(f"─────────────────────────────────────────────────────")
    print(f"Total ciclos:             {len(ciclos)}")
    print(f"  TP normales:            {tp_normales}")
    print(f"  Con reentrada cerrado:  {con_reentrada - abiertos if con_reentrada > abiertos else con_reentrada}")
    print(f"  Ciclos abiertos:        {abiertos}")
    print('='*60)

    print("\nÚltimos 10 ciclos:")
    cols_show = ['fecha_entrada_1', 'precio_entrada_1', 'lote_1', 'precio_reentrada',
                 'lote_2', 'fecha_salida', 'resultado', 'pnl_total', 'capital_despues']
    print(ciclos[cols_show].tail(10).to_string(index=False))

    # ── 11. Guardar resultados ─────────────────────────────────────────────────
    ciclos.to_csv(os.path.join(SALIDA, 'ciclos_inversionista_m15.csv'), index=False)
    resultados_validos.to_csv(os.path.join(SALIDA, 'resultados_modelos_thresholds.csv'), index=False)
    joblib.dump(mejor_modelo, os.path.join(SALIDA, 'modelo_compra_nas100.joblib'))

    metadata = {
        'mejor_experimento': mejor_experimento,
        'mejor_modelo': mejor_modelo_nombre,
        'threshold_final': THRESHOLD_FINAL,
        'features': features,
        'tp_normal': TP_NORMAL,
        'caida_reentrada': CAIDA_REENTRADA,
        'utilidad_ciclo_pct': UTILIDAD_CICLO_PCT,
        'multiplicador_reentrada': MULTIPLICADOR_REENTRADA,
        'riesgo_caida': RIESGO_CAIDA,
        'valor_por_punto_por_lote': VALOR_POR_PUNTO_POR_LOTE
    }
    with open(os.path.join(SALIDA, 'metadata_modelo.json'), 'w') as f:
        json.dump(metadata, f, indent=4, default=str)

    print(f"\nArchivos guardados en: {SALIDA}")
else:
    print("No se generaron ciclos.")
