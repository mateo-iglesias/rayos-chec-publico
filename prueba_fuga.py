"""Altera los datos posteriores a una fecha y comprueba que las variables hasta fecha+h no cambien."""
import numpy as np
import pandas as pd
from rayos_chec import limpiar, panel, variables

d = limpiar(pd.read_csv("datos/rayos_chec.csv"))
d = d[d.circuito.isin(sorted(d.circuito.unique())[::8])]
sub = d.groupby("circuito").nombre_subestacion.last()
corte = pd.Timestamp("2023-06-15")
e = d.copy()
fut = e.fecha > corte
e.loc[fut, "total_rayos"] = np.random.default_rng(1).integers(1, 999, fut.sum())
e = e[~fut | (e.index % 3 > 0)]
for h in (1, 3):
    a, b = (variables(*panel(x, 180), sub, h) for x in (d, e))
    lim = corte + pd.Timedelta(days=h)
    a, b = (x[x.fecha <= lim].drop(columns="y").reset_index(drop=True) for x in (a, b))
    pd.testing.assert_frame_equal(a, b)
    print(f"h={h}: {len(a):,} filas iguales hasta {lim:%Y-%m-%d}; sin fuga")
