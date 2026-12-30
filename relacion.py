"""Asociación entre rayos e interrupciones no programadas, por circuito y mes (circuitos 23L).

Regresión de Poisson. Errores agrupados por circuito y por mes a la vez, porque una misma
tormenta afecta a muchos circuitos. Es asociación: los rayos llegan con lluvia y viento.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

t = pd.read_csv("datos/union_circuito_mes.csv")
t = t[(t.clase == "23L") & t.en_rayos].sort_values(["circuito", "mes"]).reset_index(drop=True)
t["mes_anio"], t["anio"] = t.mes.str[5:], t.mes.str[:4]
t["log_usuarios"], t["log_rayos"] = np.log(t.usuarios), np.log1p(t.rayos)
t["todos_por_trafo"] = (t.np_inter + t.catastrofe_inter + t.stn_str_inter) / t.trafos
t["programados_por_trafo"] = t.prog_inter / t.trafos
# Rayos del mes siguiente y del anterior, tomados del mes calendario contiguo.
per = pd.PeriodIndex(t.mes, freq="M")
s = pd.Series(t.dias_con_rayos.values, index=pd.MultiIndex.from_arrays([t.circuito, per]))
for n, k in (("dias_mes_siguiente", 1), ("dias_mes_anterior", -1)):
    t[n] = s.reindex(pd.MultiIndex.from_arrays([t.circuito, per + k])).values
t["tramo"] = pd.cut(t.dias_con_rayos, [-1, 0, 2, 5, 10, 31], labels=["0", "1-2", "3-5", "6-10", "11+"])


def ajustar(d, y, xs, fijos, usuarios=True):
    d = d.dropna(subset=[y] + xs)
    d = d[d.groupby("circuito")[y].transform("sum") > 0]
    X = pd.concat([d[xs + (["log_usuarios"] if usuarios else [])].astype(float)] +
                  [pd.get_dummies(d[f], prefix=f, drop_first=True, dtype=float) for f in fijos], axis=1)
    g = np.column_stack([pd.factorize(d.circuito)[0], pd.factorize(d.mes)[0]])
    m = sm.GLM(d[y], sm.add_constant(X), family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds={"groups": g})
    assert m.converged
    return {x: [round(float(100 * (np.exp(v) - 1)), 1) for v in (m.params[x], *m.conf_int().loc[x])] for x in xs} | {"n": len(d)}


PED, EST = ["circuito", "mes_anio"], ["circuito", "mes"]
Y, D = "cortes_por_usuario", ["dias_con_rayos"]
tr = pd.get_dummies(t.tramo, prefix="d", dtype=float).drop(columns="d_0")
t = t.join(tr)

if __name__ == "__main__":
    R = {
        "A. pedido: circuito + mes del año + usuarios": ajustar(t, Y, D, PED),
        "A2. A + año": ajustar(t, Y, D, PED + ["anio"]),
        "B. estricto: circuito + mes calendario + usuarios": ajustar(t, Y, D, EST),
        "B por tramos (vs 0 días)": ajustar(t, Y, list(tr), EST),
        "A por tramos (vs 0 días)": ajustar(t, Y, list(tr), PED),
        "B con log(rayos)": ajustar(t, Y, ["log_rayos"], EST),
        "B minutos por usuario": ajustar(t, "minutos_por_usuario", D, EST),
        "B incluye catástrofes y STN/STR": ajustar(t, "todos_por_trafo", D, EST),
        "B 2014-2017": ajustar(t[t.anio <= "2017"], Y, D, EST),
        "B 2018-2020": ajustar(t[t.anio >= "2018"], Y, D, EST),
        "B sin 2019": ajustar(t[t.anio != "2019"], Y, D, EST),
        "CONTROL A: rayos del mes siguiente": ajustar(t, Y, D + ["dias_mes_siguiente", "dias_mes_anterior"], PED),
        "CONTROL B: rayos del mes siguiente": ajustar(t, Y, D + ["dias_mes_siguiente", "dias_mes_anterior"], EST),
        "CONTROL A: cortes programados": ajustar(t, "programados_por_trafo", D, PED),
        "CONTROL B: cortes programados": ajustar(t, "programados_por_trafo", D, EST),
    }
    print("filas", len(t), "circuitos", t.circuito.nunique(), "| cambio % [IC 95 %] por día adicional con rayos (o por tramo)")
    for k, v in R.items():
        print(k, v, flush=True)
    print(t.groupby("tramo", observed=True).agg(filas=("mes", "size"), cortes=(Y, "mean"), minutos=("minutos_por_usuario", "mean")).round(2).to_string())
    print(t[["dias_con_rayos", "rayos", Y, "minutos_por_usuario"]].describe().round(2).to_string())
    print("max cortes:", t.nlargest(4, Y)[["circuito", "mes", "usuarios", Y, "dias_con_rayos"]].to_string())
    Path("salidas/relacion").mkdir(parents=True, exist_ok=True)
    Path("salidas/relacion/resultados.json").write_text(json.dumps(R, indent=1, ensure_ascii=False))
