"""Riesgo de rayos por circuito de la CHEC (datos abiertos, datos.gov.co kscf-fk2u).

Uso:  python rayos_chec.py                 descarga los datos y entrena
      python rayos_chec.py --horizonte 3   predice a 3 dias
      python rayos_chec.py --csv x.csv     usa un CSV local
Proyecto independiente, sin vinculo con la CHEC.
"""
import argparse
import io
import json
import urllib.parse
import urllib.request
from pathlib import Path

import folium
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

URL = "https://www.datos.gov.co/resource/kscf-fk2u.csv"
SAL = Path("salidas")


def descargar(destino, pagina=50000):
    partes, desde = [], 0
    while True:
        q = urllib.parse.urlencode({"$limit": pagina, "$offset": desde, "$order": ":id"})
        with urllib.request.urlopen(f"{URL}?{q}", timeout=120) as r:
            p = pd.read_csv(io.BytesIO(r.read()))
        partes.append(p)
        desde += len(p)
        print(f"  {desde:,} filas")
        if len(p) < pagina:
            break
    df = pd.concat(partes, ignore_index=True)
    df.to_csv(destino, index=False)
    return df


def limpiar(df):
    df = df.copy()
    df["fecha"] = pd.to_datetime(
        dict(year=df.anyo, month=df.mes, day=df.dia), errors="coerce")
    n = len(df)
    df = df.dropna(subset=["fecha", "circuito"])
    df["circuito"] = df.circuito.astype(str).str.strip().str.upper()
    df["nombre_municipio"] = df.nombre_municipio.str.strip().str.upper()
    # Solo circuitos con codigo tipo PSV23L13: suman mas del 99 % de los rayos.
    df = df[df.circuito.str.fullmatch(r"[A-Z0-9]{3}\d{2}L\d{2}")]
    # Los repetidos (ultimo dia del mes, desde jul-2020) parecen un dia repartido
    # entre dos cargas mensuales: se suman. Es una hipotesis, no esta confirmada.
    df = df.sort_values("fecha").groupby(["circuito", "fecha"], as_index=False).agg(
        {c: "sum" if c == "total_rayos" else "last"
         for c in df.columns if c not in ("circuito", "fecha")})
    print(f"Limpieza: {n:,} -> {len(df):,} filas")
    return df


def panel(df, ventana):
    """Matriz dia x circuito. Sin registro = 0 rayos (la fuente solo lista dias con rayos).

    Un circuito esta activo si tuvo algun rayo en los ultimos `ventana` dias. Solo mira
    hacia atras: usar su ultima aparicion seria usar informacion del futuro.
    """
    m = df.pivot(index="fecha", columns="circuito", values="total_rayos")
    m = m.reindex(pd.date_range(m.index.min(), m.index.max()))
    activo = m.notna().astype(float).rolling(ventana, min_periods=1).max() > 0
    return m.fillna(0), activo


def variables(total, activo, sub, h):
    """Todo se calcula con datos hasta el dia t-h: nada del futuro entra al modelo."""
    m = total.where(activo)
    lg = np.log1p(m)
    hay = (m > 0).astype(float).where(m.notna())
    # Se evalua el dia t en los circuitos que ya se sabia activos en t-h.
    f = {"y": (total > 0).astype(float).where(activo.shift(h, fill_value=False))}
    for k in (0, 1, 2, 6):
        f[f"rayos_hace_{h + k}"] = lg.shift(h + k)
    for v in (3, 7, 30):
        f[f"media_{v}d"] = lg.rolling(v, min_periods=1).mean().shift(h)
        f[f"dias_con_{v}d"] = hay.rolling(v, min_periods=1).mean().shift(h)
    f["historico"] = hay.expanding(30).mean().shift(h)
    red = hay.mean(axis=1)
    zona = hay.T.groupby(sub.reindex(m.columns).values).transform("mean").T
    f["subestacion_ayer"] = zona.shift(h)
    f["red_ayer"] = pd.DataFrame({c: red.shift(h) for c in m}, index=m.index)
    f["red_7d"] = pd.DataFrame(
        {c: red.rolling(7, min_periods=1).mean().shift(h) for c in m}, index=m.index)
    t = pd.concat({k: v.stack() for k, v in f.items()}, axis=1)
    t.index.names = ["fecha", "circuito"]
    t = t.dropna(subset=["y"]).reset_index()
    ang = 2 * np.pi * t.fecha.dt.day_of_year / 365.25
    t["sen"], t["cos"], t["mes"] = np.sin(ang), np.cos(ang), t.fecha.dt.month
    return t


def captura(t, p, frac=0.2):
    """De los circuitos-dia con rayos, % que cae en el 20 % que el modelo marca cada dia."""
    d = captura_diaria(t, p, frac)
    return float(d.dentro.sum() / d.total.sum())


def captura_diaria(t, p, frac=0.2):
    # Empates al azar con semilla fija: por orden alfabetico sesgaria las referencias.
    x = pd.DataFrame({"fecha": t.fecha.values, "y": t.y.values, "p": np.asarray(p)})
    x = x.sample(frac=1, random_state=7)
    r = x.groupby("fecha").p.rank(pct=True, method="first")
    x["dentro"] = x.y.where(r > 1 - frac, 0)
    return x.groupby("fecha").agg(dentro=("dentro", "sum"), total=("y", "sum"))


def diferencia(t, p, q, n=200):
    """Modelo menos referencia, con intervalo del 95 % remuestreando semanas completas."""
    y, p, q = t.y.values, np.asarray(p), np.asarray(q)
    sem = ((t.fecha - t.fecha.min()).dt.days // 7).values
    filas = [np.flatnonzero(sem == s) for s in np.unique(sem)]
    ds = (captura_diaria(t, p).add_suffix("_p").join(captura_diaria(t, q).add_suffix("_q")))
    ds = ds.groupby((ds.index - ds.index.min()).days // 7).sum()
    rng = np.random.default_rng(7)
    bot = {"PR_AUC": [], "Brier": [], "captura_top20": []}
    for _ in range(n):
        k = rng.integers(0, len(filas), len(filas))
        i, c = np.concatenate([filas[j] for j in k]), ds.iloc[k].sum()
        bot["PR_AUC"].append(average_precision_score(y[i], p[i]) - average_precision_score(y[i], q[i]))
        bot["Brier"].append(np.mean((p[i] - y[i]) ** 2 - (q[i] - y[i]) ** 2))
        bot["captura_top20"].append(c.dentro_p / c.total_p - c.dentro_q / c.total_q)
    return {m: [round(float(v), 4) for v in np.percentile(b, [2.5, 97.5])] for m, b in bot.items()}


def medir(t, p):
    return {"ROC_AUC": round(roc_auc_score(t.y, p), 3),
            "PR_AUC": round(average_precision_score(t.y, p), 3),
            "Brier": round(brier_score_loss(t.y, p), 4),
            "captura_top20": round(captura(t, p), 3)}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--csv")
    a.add_argument("--horizonte", type=int, default=1)
    a.add_argument("--ventana", type=int, default=180, help="dias sin rayos para dar un circuito por inactivo")
    a.add_argument("--salida", help="carpeta de resultados (por defecto salidas/h<horizonte>)")
    a = a.parse_args()
    if a.horizonte < 1:
        raise SystemExit("--horizonte debe ser 1 o mas")
    sal = Path(a.salida) if a.salida else SAL / f"h{a.horizonte}"
    sal.mkdir(parents=True, exist_ok=True)
    cache = Path("datos/rayos_chec.csv")
    cache.parent.mkdir(exist_ok=True)
    if a.csv:
        crudo = pd.read_csv(a.csv)
    elif cache.exists():
        crudo = pd.read_csv(cache)
    else:
        print("Descargando...")
        crudo = descargar(cache)

    df = limpiar(crudo)
    info = df.groupby("circuito").agg(
        subestacion=("nombre_subestacion", "last"), municipio=("nombre_municipio", "last"),
        lat=("latitud", "median"), lon=("longitud", "median"))
    t = variables(*panel(df, a.ventana), info.subestacion, a.horizonte)

    # Corte por tiempo, nunca al azar.
    tr = t[t.fecha < "2022-01-01"]
    va = t[(t.fecha >= "2022-01-01") & (t.fecha < "2023-01-01")]
    te = t[t.fecha >= "2023-01-01"].copy()
    xs = [c for c in t if c not in ("y", "fecha", "circuito")]
    mod = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=63,
                             min_child_samples=200, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.8, random_state=7, verbose=-1)
    mod.fit(tr[xs], tr.y, eval_X=va[xs], eval_y=va.y, eval_metric="binary_logloss",
            callbacks=[lgb.early_stopping(100, verbose=False)])
    te["riesgo"] = mod.predict_proba(te[xs])[:, 1]

    # Referencias que el modelo tiene que superar.
    clima = tr.groupby(["circuito", "mes"]).y.mean().rename("clima").reset_index()
    pc = te[["circuito", "mes"]].merge(clima, how="left").clima.fillna(tr.y.mean()).values
    pp = (te[f"rayos_hace_{a.horizonte}"].fillna(0) > 0).astype(float).values
    res = {"horizonte_dias": a.horizonte, "ventana_dias": a.ventana,
           "circuitos_prueba": int(te.circuito.nunique()), "arboles": int(mod.best_iteration_), "prueba": f"{te.fecha.min():%Y-%m-%d} a {te.fecha.max():%Y-%m-%d}",
           "tasa_base": round(float(te.y.mean()), 3), "modelo": medir(te, te.riesgo.values),
           "promedio_del_mes": medir(te, pc), "igual_que_ultimo_dato": medir(te, pp),
           "IC95_modelo_menos_promedio": diferencia(te, te.riesgo.values, pc),
           "IC95_modelo_menos_ultimo": diferencia(te, te.riesgo.values, pp)}
    (sal / "metricas.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))

    imp = pd.Series(mod.booster_.feature_importance("gain"), xs).sort_values(ascending=False)
    (imp / imp.sum()).round(4).to_csv(sal / "importancia.csv", header=["peso"])
    rank = (te.groupby("circuito").agg(riesgo_medio=("riesgo", "mean"), frecuencia_real=("y", "mean"))
              .join(info).sort_values("riesgo_medio", ascending=False).round(4))
    rank.to_csv(sal / "circuitos.csv")

    s = rank.dropna(subset=["lat", "lon"]).groupby("subestacion").agg(
        riesgo=("riesgo_medio", "mean"), lat=("lat", "first"), lon=("lon", "first"),
        municipio=("municipio", "first"), n=("lat", "size"))
    mapa = folium.Map([s.lat.mean(), s.lon.mean()], zoom_start=9, tiles="OpenStreetMap")
    lo, hi = s.riesgo.min(), s.riesgo.max()
    for nom, r in s.iterrows():
        x = (r.riesgo - lo) / (hi - lo + 1e-9)
        folium.CircleMarker([r.lat, r.lon], radius=6 + 12 * x, weight=1, color="#7a1f00",
                            fill=True, fill_opacity=0.25 + 0.6 * x, fill_color="#d9480f",
                            tooltip=f"{nom} ({r.municipio}): {r.riesgo:.0%} de riesgo medio diario, {r.n} circuitos").add_to(mapa)
    mapa.save(sal / "mapa.html")
    print(f"Listo: revisa la carpeta '{sal}'")


if __name__ == "__main__":
    main()
