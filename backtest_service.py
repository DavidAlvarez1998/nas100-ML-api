"""
Motor de backtesting. Recibe el df_test con señales pre-computadas
y los parámetros de la estrategia, y devuelve los ciclos y el resumen.
"""
import pandas as pd


def calcular_lote(capital, precio_entrada, riesgo_pct, caida_pct, valor_por_punto):
    perdida_max    = capital * riesgo_pct
    puntos_caida   = precio_entrada * caida_pct
    perdida_1_lote = puntos_caida * valor_por_punto
    return perdida_max / perdida_1_lote if perdida_1_lote > 0 else 0


def run_backtest(df_test: pd.DataFrame, params: dict) -> tuple[list[dict], dict]:
    capital_inicial        = params["capital_inicial"]
    tp_normal              = params["tp_normal"]
    caida_reentrada        = params["caida_reentrada"]
    multiplicador_reentrada= params["multiplicador_reentrada"]
    riesgo_caida           = params["riesgo_caida"]
    utilidad_ciclo_pct     = params["utilidad_ciclo_pct"]
    valor_por_punto        = params["valor_por_punto"]

    ciclos  = []
    capital = capital_inicial
    i       = 0
    data    = df_test.reset_index(drop=True)

    while i < len(data):
        fila = data.iloc[i]
        if fila["senal_compra_final"] != 1:
            i += 1
            continue

        fecha_e1   = str(fila["datetime"])[:10]
        precio_e1  = float(fila["close"])
        lote_1     = calcular_lote(capital, precio_e1, riesgo_caida, caida_reentrada, valor_por_punto)
        tp_precio  = precio_e1 * (1 + tp_normal)
        nivel_ree  = precio_e1 * (1 - caida_reentrada)
        probabilidad = float(fila.get("probabilidad_compra", 0))
        ciclo_cerrado = False

        for j in range(i + 1, len(data)):
            fut      = data.iloc[j]
            toca_tp  = fut["high"] >= tp_precio
            toca_ree = fut["low"]  <= nivel_ree

            if toca_tp and toca_ree:   # conservador: caída primero
                toca_tp = False

            if toca_tp:
                pnl      = (tp_precio - precio_e1) * valor_por_punto * lote_1
                capital += pnl
                ciclos.append({
                    "fecha_entrada": fecha_e1,
                    "precio_entrada": round(precio_e1, 2),
                    "lote_1": round(lote_1, 4),
                    "fecha_reentrada": None,
                    "precio_reentrada": None,
                    "lote_2": 0.0,
                    "fecha_salida": str(fut["datetime"])[:10],
                    "precio_salida": round(tp_precio, 2),
                    "resultado": "TP_NORMAL",
                    "hubo_reentrada": False,
                    "pnl_total": round(pnl, 2),
                    "capital_despues": round(capital, 2),
                    "velas_en_ciclo": j - i,
                    "probabilidad": round(probabilidad, 4),
                })
                i = j
                ciclo_cerrado = True
                break

            if toca_ree:
                fecha_ree  = str(fut["datetime"])[:10]
                precio_ree = nivel_ree
                lote_2     = lote_1 * multiplicador_reentrada
                util_obj   = capital * utilidad_ciclo_pct

                for k in range(j + 1, len(data)):
                    rec    = data.iloc[k]
                    pnl_1  = (rec["high"] - precio_e1)  * valor_por_punto * lote_1
                    pnl_2  = (rec["high"] - precio_ree) * valor_por_punto * lote_2

                    if pnl_1 + pnl_2 >= util_obj:
                        num         = (util_obj
                                       + precio_e1  * valor_por_punto * lote_1
                                       + precio_ree * valor_por_punto * lote_2)
                        den         = valor_por_punto * (lote_1 + lote_2)
                        precio_sal  = num / den
                        pnl_f1      = (precio_sal - precio_e1)  * valor_por_punto * lote_1
                        pnl_f2      = (precio_sal - precio_ree) * valor_por_punto * lote_2
                        pnl_final   = pnl_f1 + pnl_f2
                        capital    += pnl_final
                        ciclos.append({
                            "fecha_entrada": fecha_e1,
                            "precio_entrada": round(precio_e1, 2),
                            "lote_1": round(lote_1, 4),
                            "fecha_reentrada": fecha_ree,
                            "precio_reentrada": round(precio_ree, 2),
                            "lote_2": round(lote_2, 4),
                            "fecha_salida": str(rec["datetime"])[:10],
                            "precio_salida": round(precio_sal, 2),
                            "resultado": "CIERRE_CICLO_CON_UTILIDAD",
                            "hubo_reentrada": True,
                            "pnl_total": round(pnl_final, 2),
                            "capital_despues": round(capital, 2),
                            "velas_en_ciclo": k - i,
                            "probabilidad": round(probabilidad, 4),
                        })
                        i = k
                        ciclo_cerrado = True
                        break

                if not ciclo_cerrado:
                    ult   = data.iloc[-1]
                    p_act = float(ult["close"])
                    p1    = (p_act - precio_e1)  * valor_por_punto * lote_1
                    p2    = (p_act - precio_ree) * valor_por_punto * lote_2
                    ciclos.append({
                        "fecha_entrada": fecha_e1,
                        "precio_entrada": round(precio_e1, 2),
                        "lote_1": round(lote_1, 4),
                        "fecha_reentrada": fecha_ree,
                        "precio_reentrada": round(precio_ree, 2),
                        "lote_2": round(lote_2, 4),
                        "fecha_salida": str(ult["datetime"])[:10],
                        "precio_salida": round(p_act, 2),
                        "resultado": "CICLO_ABIERTO_FIN_DATA",
                        "hubo_reentrada": True,
                        "pnl_total": round(p1 + p2, 2),
                        "capital_despues": round(capital + p1 + p2, 2),
                        "velas_en_ciclo": len(data) - 1 - i,
                        "probabilidad": round(probabilidad, 4),
                    })
                    i = len(data) - 1
                    ciclo_cerrado = True
                break

        if not ciclo_cerrado:
            ult   = data.iloc[-1]
            p_act = float(ult["close"])
            pnl   = (p_act - precio_e1) * valor_por_punto * lote_1
            ciclos.append({
                "fecha_entrada": fecha_e1,
                "precio_entrada": round(precio_e1, 2),
                "lote_1": round(lote_1, 4),
                "fecha_reentrada": None,
                "precio_reentrada": None,
                "lote_2": 0.0,
                "fecha_salida": str(ult["datetime"])[:10],
                "precio_salida": round(p_act, 2),
                "resultado": "ABIERTA_FIN_DATA",
                "hubo_reentrada": False,
                "pnl_total": round(pnl, 2),
                "capital_despues": round(capital + pnl, 2),
                "velas_en_ciclo": len(data) - 1 - i,
                "probabilidad": round(probabilidad, 4),
            })
            i = len(data) - 1

        i += 1

    # ── Resumen ───────────────────────────────────────────────────────────────
    if ciclos:
        capital_final  = ciclos[-1]["capital_despues"]
        pnl_total      = sum(c["pnl_total"] for c in ciclos)
        tp_normales    = sum(1 for c in ciclos if c["resultado"] == "TP_NORMAL")
        con_reentrada  = sum(1 for c in ciclos if c["hubo_reentrada"])
        abiertos       = sum(1 for c in ciclos if "FIN_DATA" in c["resultado"])
        cap_minimo     = min(c["capital_despues"] for c in ciclos)
        ganadores      = sum(1 for c in ciclos if c["pnl_total"] > 0)
    else:
        capital_final = capital_inicial
        pnl_total = 0.0
        tp_normales = con_reentrada = abiertos = ganadores = 0
        cap_minimo = capital_inicial

    resumen = {
        "capital_inicial":  capital_inicial,
        "capital_final":    round(capital_final, 2),
        "rendimiento_pct":  round((capital_final - capital_inicial) / capital_inicial * 100, 2),
        "pnl_total":        round(pnl_total, 2),
        "pnl_promedio":     round(pnl_total / len(ciclos), 2) if ciclos else 0.0,
        "capital_minimo":   round(cap_minimo, 2),
        "total_ciclos":     len(ciclos),
        "tp_normales":      tp_normales,
        "con_reentrada":    con_reentrada,
        "ciclos_abiertos":  abiertos,
        "win_rate_pct":     round(ganadores / len(ciclos) * 100, 1) if ciclos else 0.0,
        "parametros": {
            "tp_normal_pct":         tp_normal * 100,
            "caida_reentrada_pct":   caida_reentrada * 100,
            "multiplicador":         multiplicador_reentrada,
            "riesgo_maximo_pct":     riesgo_caida * 100,
            "utilidad_ciclo_pct":    utilidad_ciclo_pct * 100,
            "valor_por_punto":       valor_por_punto,
        },
    }

    # Agregar id secuencial
    for idx, c in enumerate(ciclos, 1):
        c["id"] = idx

    return ciclos, resumen
