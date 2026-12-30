"""Comparaciones más exigentes: Poisson con efectos fijos absorbidos (muchos grupos)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from relacion import t, Y


def absorber(M, w, gs):
    M = M.copy()
    for _ in range(3000):
        antes = M.copy()
        for g, n in gs:
            sw = np.bincount(g, w, n)
            for j in range(M.shape[1]):
                M[:, j] -= (np.bincount(g, w * M[:, j], n) / sw)[g]
        if np.abs(M - antes).max() < 1e-9:
            return M
    raise RuntimeError("no converge")


def ppml(d, y, xs, fijos):
    d = d.dropna(subset=[y] + xs)
    while True:  # grupos sin ningún corte no aportan información
        k = np.logical_and.reduce([d.groupby(f)[y].transform("sum") > 0 for f in fijos])
        if k.all():
            break
        d = d[k]
    gs = [(pd.factorize(d[f])[0], d[f].nunique()) for f in fijos]
    yy, X = d[y].to_numpy(float), d[xs].to_numpy(float)
    mu, b = (yy + yy.mean()) / 2, np.zeros(len(xs))
    for _ in range(100):
        z = np.log(mu) + (yy - mu) / mu
        R = absorber(np.column_stack([z, X]), mu, gs)
        Xr = R[:, 1:]
        nb = np.linalg.solve(Xr.T @ (mu[:, None] * Xr), Xr.T @ (mu * R[:, 0]))
        e = R[:, 0] - Xr @ nb
        mu, dif, b = np.exp(np.clip(z - e, -30, 30)), np.abs(nb - b).max(), nb
        if dif < 1e-8:
            break
    A = np.linalg.inv(Xr.T @ (mu[:, None] * Xr))
    S = Xr * (yy - mu)[:, None]
    def carne(g):
        h = pd.DataFrame(S).groupby(g).sum().to_numpy()
        return h.T @ h * len(h) / (len(h) - 1)
    c, m = d.circuito.to_numpy(), d.mes.to_numpy()
    se = np.sqrt(np.diag(A @ (carne(c) + carne(m) - carne(c + m)) @ A))
    return {x: [round(float(100 * (np.exp(v) - 1)), 1) for v in (b[i], b[i] - 1.96 * se[i], b[i] + 1.96 * se[i])]
            for i, x in enumerate(xs)} | {"n": len(d)}


t["circ_anio"], t["muni_mes"], t["sub_mes"] = t.circuito + t.anio, t.municipio + t.mes, t.subestacion + t.mes
D, P = ["dias_con_rayos", "log_usuarios"], "programados_por_trafo"
top = t.groupby("circuito")[Y].mean().nlargest(10).index
R = {}
for n, fijos in {"B (repetida, para validar)": ["circuito", "mes"], "C. circuito-año + mes": ["circ_anio", "mes"],
                 "D. circuito + municipio-mes": ["circuito", "muni_mes"], "E. circuito + subestación-mes": ["circuito", "sub_mes"]}.items():
    R[n + " | no programados"] = ppml(t, Y, D, fijos)
    R[n + " | programados"] = ppml(t, P, D, fijos)
R["B controlando cortes programados"] = ppml(t, Y, D + [P], ["circuito", "mes"])
R["B sin los 10 circuitos con más cortes"] = ppml(t[~t.circuito.isin(top)], Y, D, ["circuito", "mes"])
R["B sin el 1 % de meses más extremos"] = ppml(t[t[Y] < t[Y].quantile(.99)], Y, D, ["circuito", "mes"])
R["C tramos"] = ppml(t, Y, ["d_1-2", "d_3-5", "d_6-10", "d_11+", "log_usuarios"], ["circ_anio", "mes"])
R["CONTROL programados: rayos del mes, anterior y siguiente"] = ppml(t, P, D + ["dias_mes_anterior", "dias_mes_siguiente"], ["circuito", "mes"])
for k, v in R.items():
    print(k, {a: b for a, b in v.items() if a != "log_usuarios"})
Path("salidas/relacion/robustez.json").write_text(json.dumps(R, indent=1, ensure_ascii=False))
