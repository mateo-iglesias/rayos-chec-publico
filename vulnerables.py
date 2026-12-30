"""Circuitos más vulnerables: cortes no programados adicionales asociados a los días con rayos.

Medida: cortes adicionales por usuario en un mes con 5 días de rayos frente a uno sin rayos
(5 es cerca del promedio). Cada circuito tiene su propia pendiente; el efecto de cada mes
calendario es común a la red. Las pendientes se acercan al promedio según su incertidumbre.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from relacion import t, Y

DIAS, REP, TOP, MIN_USU = 5, 300, 20, 100
t = t[t.groupby("circuito").mes.transform("size") >= 36]
t = t[t.groupby("circuito").dias_con_rayos.transform("max") >= DIAS]
y = t.pivot(index="circuito", columns="mes", values=Y)
d = t.pivot(index="circuito", columns="mes", values="dias_con_rayos").reindex_like(y)
circ, meses = y.index, y.columns
anio = np.array([m[:4] for m in meses])
OK, y, d = y.notna().to_numpy(float), y.fillna(0).to_numpy(), d.fillna(0).to_numpy()


def ajustar(w, grupos=None):
    """Poisson con intercepto por circuito (y grupo de meses), efecto de mes y pendiente propia."""
    W = OK * w
    gr = [np.ones(len(meses), bool)] if grupos is None else [grupos == g for g in np.unique(grupos)]
    b, g, u = np.full(len(y), 0.04), np.zeros(len(meses)), w > 0
    for k in range(500):
        mu, m1 = np.zeros_like(y), np.zeros_like(y)
        e = W * np.exp(np.clip(b[:, None] * d + g, -30, 30))
        for q in gr:
            s = e[:, q].sum(1, keepdims=True)
            s[s == 0] = 1
            mu[:, q] = e[:, q] * (W * y)[:, q].sum(1, keepdims=True) / s
            m1[:, q] = (e * d)[:, q].sum(1, keepdims=True) / s
        info = (mu * (d - m1) ** 2).sum(1)
        paso = np.clip(((W * y - mu) * (d - m1)).sum(1) / np.maximum(info, 1e-9), -.1, .1)
        dg = np.zeros(len(meses))
        dg[u] = np.log(np.maximum((W * y).sum(0)[u], 1e-9) / np.maximum(mu.sum(0)[u], 1e-9))
        b = np.clip(b + paso, -.5, .5)
        g = g + dg
        if max(np.abs(paso).max(), np.abs(dg).max()) < 1e-6:
            break
    return b, g, k


def bloques(sel, rng):
    """Remuestrea bloques de 3 meses seguidos, para respetar tormentas y rachas."""
    i = np.flatnonzero(sel)
    ini = rng.integers(0, len(i) - 2, len(i) // 3 + 1)
    j = np.concatenate([i[a:a + 3] for a in ini])[:len(i)]
    return np.bincount(j, minlength=len(meses)).astype(float)


def encoger(b, se):
    """Empirical Bayes: varianza real entre circuitos (Paule-Mandel) y media ponderada."""
    lo, hi = 0.0, 1.0
    for _ in range(80):
        v = (lo + hi) / 2
        p = 1 / (se ** 2 + v)
        m = (p * b).sum() / p.sum()
        lo, hi = (v, hi) if (p * (b - m) ** 2).sum() > len(b) - 1 else (lo, v)
    p = 1 / (se ** 2 + v)
    m = (p * b).sum() / p.sum()
    r = v / (v + se ** 2)
    return m + r * (b - m), np.sqrt(r * se ** 2 + (1 - r) ** 2 / p.sum()), m, np.sqrt(v)


def extra(b, g, w, ref):
    """Cortes adicionales por usuario con DIAS días de rayos frente a cero, en un mes promedio."""
    W = OK * w
    base = (W * y).sum(1) / np.maximum((W * np.exp(b[:, None] * d + g)).sum(1), 1e-9) * np.exp(g[ref]).mean()
    return base * (np.exp(DIAS * b) - 1), base


def analizar(sel, grupos=None, rep=REP, semilla=7):
    rng = np.random.default_rng(semilla)
    w = sel.astype(float)
    b, g, k = ajustar(w, grupos)
    ws = [bloques(sel, rng) for _ in range(rep)]
    bs = [ajustar(x, grupos)[0] for x in ws]
    # Rango intercuartílico: resiste réplicas extremas.
    q = np.percentile(bs, [25, 75], axis=0)
    se = np.maximum((q[1] - q[0]) / 1.349, 1e-3)
    be, sp, m, tau = encoger(b, se)
    # Cada simulación varía la pendiente y también los meses que fijan el nivel base.
    sims = np.array([extra(rng.normal(be, sp), g, ws[i % rep], sel)[0] for i in range(4000)])
    return dict(b=b, se=se, be=be, sp=sp, g=g, m=m, tau=tau, sims=sims, ex=extra(be, g, w, sel), it=k)


if __name__ == "__main__":
    todo = np.ones(len(meses), bool)
    p1, p2 = np.array([m < "2017-07" for m in meses]), np.array([m >= "2017-07" for m in meses])
    with ProcessPoolExecutor(4) as ex:
        A, U, V, C = [q.result() for q in [ex.submit(analizar, todo), ex.submit(analizar, p1, None, 150, 8),
                                           ex.submit(analizar, p2, None, 150, 9), ex.submit(analizar, todo, anio, 150, 10)]]
    # La lista solo compara circuitos con usuarios suficientes; el modelo usa todos.
    gr = (t.groupby("circuito").usuarios.last().loc[circ] >= MIN_USU).to_numpy()
    circ = circ[gr]
    S = A["sims"][:, gr]
    orden = (-S).argsort(1).argsort(1) + 1
    info = t.groupby("circuito").agg(subestacion=("subestacion", "last"), municipio=("municipio", "last"),
                                     usuarios=("usuarios", "last"), cortes_mes=(Y, "mean"), dias_rayos_mes=("dias_con_rayos", "mean"))
    r = info.loc[circ].assign(
        cortes_extra=np.median(S, 0), extra_min=np.percentile(S, 2.5, 0), extra_max=np.percentile(S, 97.5, 0),
        cortes_sin_rayos=A["ex"][1][gr], aumento_pct=100 * (np.exp(DIAS * A["be"][gr]) - 1),
        aumento_min=100 * (np.exp(DIAS * (A["be"] - 1.96 * A["sp"])[gr]) - 1), aumento_max=100 * (np.exp(DIAS * (A["be"] + 1.96 * A["sp"])[gr]) - 1),
        prob_top20=(orden <= TOP).mean(0), puesto_min=np.percentile(orden, 2.5, 0), puesto_max=np.percentile(orden, 97.5, 0))
    red = np.median(S)
    r["supera_mediana_red"] = r.extra_min > red
    r = r.sort_values("cortes_extra", ascending=False)
    r.insert(0, "puesto", range(1, len(r) + 1))
    sal = Path("salidas/vulnerables")
    sal.mkdir(parents=True, exist_ok=True)
    print(f"{len(r)} circuitos | pendiente media {100 * (np.exp(A['m']) - 1):.1f} % por día, desviación entre circuitos {A['tau']:.3f}, iteraciones {A['it']}")
    print(f"mediana de la red: {red:.2f} cortes extra | por encima con 95 %: {r.supera_mediana_red.sum()} | prob_top20>=0.8: {(r.prob_top20 >= .8).sum()} | extra_min>0: {(r.extra_min > 0).sum()}")

    # Estabilidad: lista con los primeros años, comprobada en los siguientes.
    e = lambda a: pd.Series(a["ex"][0][gr], circ)
    sp = lambda a, b: round(float(a.corr(b, method="spearman")), 2)
    e1, e2, e0, ec = e(U), e(V), e(A), pd.Series(extra(C["be"], A["g"], todo.astype(float), todo)[0][gr], circ)
    t1 = e1.nlargest(TOP).index
    est = {"n": len(r), "correlacion_extra_1a_2a_mitad": sp(e1, e2),
           "correlacion_pendiente_1a_2a_mitad": sp(pd.Series(U["be"][gr], circ), pd.Series(V["be"][gr], circ)),
           "top20_1a_mitad_que_repite": int(len(set(t1) & set(e2.nlargest(TOP).index))), "esperado_al_azar": round(TOP * TOP / len(r), 1),
           "extra_2a_mitad_top20_previo": round(float(e2[t1].mean()), 2), "extra_2a_mitad_resto": round(float(e2.drop(t1).mean()), 2),
           "correlacion_con_circuito_anio": sp(e0, ec), "top20_comun_con_circuito_anio": int(len(set(e0.nlargest(TOP).index) & set(ec.nlargest(TOP).index))),
           "correlacion_extra_vs_cortes_promedio": sp(e0, r.cortes_mes)}
    print(json.dumps(est, indent=1))
    print("top 20 1a mitad que repite:", sorted(set(t1) & set(e2.nlargest(TOP).index)))
    (sal / "estabilidad.json").write_text(json.dumps(est, indent=1))
    # Consistente: supera la mediana de la red con 95 % y también en cada mitad del periodo.
    r["consistente"] = r.supera_mediana_red & (e1 > e1.median()).loc[r.index] & (e2 > e2.median()).loc[r.index]
    r.round(3).to_csv(sal / "circuitos.csv")
    print("consistentes:", r.consistente.sum(), "| en top 20:", r.consistente.head(TOP).sum())
    print(r[["puesto", "municipio", "usuarios", "cortes_mes", "dias_rayos_mes", "cortes_sin_rayos", "cortes_extra", "extra_min", "extra_max", "aumento_pct", "prob_top20", "puesto_min", "puesto_max", "supera_mediana_red", "consistente"]].head(26).round(2).to_string())
    print("municipios de los consistentes:", r[r.consistente].municipio.value_counts().to_dict())
    print("menores de", MIN_USU, "usuarios fuera de la lista:", int((~gr).sum()))
