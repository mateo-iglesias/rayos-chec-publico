"""Revisión de calidad de los datos de rayos (datos.gov.co, kscf-fk2u)."""
from pathlib import Path
import pandas as pd

d = pd.read_csv(Path(__file__).parent / "datos" / "rayos_chec.csv")
print("filas", len(d), "| nulos:", d.isna().sum()[lambda s: s > 0].to_dict())
d["fecha"] = pd.to_datetime(dict(year=d.anyo, month=d.mes, day=d.dia), errors="coerce")
print("fechas inválidas", d.fecha.isna().sum(), "| rango", d.fecha.min(), d.fecha.max())
print("total_rayos:", d.total_rayos.describe().to_dict(), "<=0:", (d.total_rayos <= 0).sum())
k = ["circuito", "fecha"]
exactas = d.duplicated().sum()
rep = d[d.duplicated(k, keep=False)].copy()
g = rep.groupby(k)
print("\nREPETIDOS: filas", len(rep), "claves", g.ngroups, "| filas exactas sobrantes", exactas)
print("tamaños de grupo", g.size().value_counts().to_dict())
print("columnas que difieren dentro del grupo:", {c: int((g[c].nunique(dropna=False) > 1).sum()) for c in d.columns if c not in k})
rep["fin_mes"] = rep.fecha.dt.is_month_end
print("claves en fin de mes", rep.drop_duplicates(k).fin_mes.sum())
print("claves por día:", rep.drop_duplicates(k).dia.value_counts().sort_index().to_dict())
print("claves por año-mes:", rep.drop_duplicates(k).groupby(["anyo", "mes"]).size().to_dict())
fm = d[d.fecha.dt.is_month_end]
print("claves totales en fin de mes", len(fm.drop_duplicates(k)))
u = d.drop_duplicates(k)
print("\nmedia rayos por clave: último día", fm.drop_duplicates(k).total_rayos.mean(), "otros", u[~u.fecha.dt.is_month_end].total_rayos.mean())
print("\nFILAS POR AÑO Y MES\n", u.pivot_table(index="anyo", columns="mes", values="dia", aggfunc="size", fill_value=0).to_string())
dias = pd.DatetimeIndex(sorted(u.fecha.dropna().unique()))
h = pd.Series(dias[1:] - dias[:-1], index=dias[:-1]).dt.days - 1
print("\nHUECOS sin ningún rayo >=7 días:\n", h[h >= 7].to_string())
print("\nCIRCUITOS", u.circuito.nunique(), "por año", u.groupby("anyo").circuito.nunique().to_dict())
c = u.groupby("circuito").fecha.agg(["min", "max", "size"])
print("aparecen después de 2014:", (c["min"].dt.year > 2014).sum(), c["min"].dt.year.value_counts().sort_index().to_dict())
print("último año visto:", c["max"].dt.year.value_counts().sort_index().to_dict())
print("con <30 días:", (c["size"] < 30).sum())
print("formato distinto de AAA00L00:", sorted(x for x in u.circuito.unique() if not pd.Series([x]).str.fullmatch(r"[A-Z]{3}\d{2}L\d{2}")[0])[:30])
for x in ["subestacion_id", "nombre_municipio", "latitud"]:
    print("circuitos con >1", x, (u.groupby("circuito")[x].nunique() > 1).sum())
print("coordenadas", u.latitud.min(), u.latitud.max(), u.longitud.min(), u.longitud.max())

print("\n--- CAUSA DE LOS REPETIDOS ---")
par = g.total_rayos.agg(["min", "max", "sum"])
ig = par[par["min"] == par["max"]]
print("pares iguales por valor:", ig["min"].value_counts().to_dict())
print("suma: mediana", par["sum"].median(), "| max/min mediana", (par["max"] / par["min"]).median())
u2 = d[d.fecha >= "2020-07-01"]
fin = u2[u2.fecha.dt.is_month_end]
dias_fin = fin.groupby("fecha").agg(claves=("circuito", "nunique"), filas=("circuito", "size"))
dias_fin["rep"] = dias_fin.filas - dias_fin.claves
print("fines de mes desde jul-2020 con repetidos", (dias_fin.rep > 0).sum(), "de", len(dias_fin))
u2 = u2.assign(dfm=u2.fecha.dt.days_in_month - u2.dia)
n_meses = u2.fecha.dt.to_period("M").nunique()
def resumen(x):
    return pd.Series({"filas/mes": len(x) / n_meses, "claves/mes": len(x.drop_duplicates(k)) / n_meses, "rayos/mes": x.total_rayos.sum() / n_meses})
print("últimos días del mes (0 = último)\n", u2[u2.dfm <= 5].groupby("dfm")[k + ["total_rayos"]].apply(resumen).round(1).to_string())
print("primeros días\n", u2[u2.dia <= 4].groupby("dia")[k + ["total_rayos"]].apply(resumen).round(1).to_string())

print("\n--- CIRCUITOS POR TIPO DE CÓDIGO ---")
u = u.assign(tipo=u.circuito.str.extract(r"^[A-Z0-9]{3}\d{2}([A-Z])\d{2}$")[0].fillna("otro"))
print(u.groupby(["tipo", "anyo"]).circuito.nunique().unstack(fill_value=0).to_string())
print("rayos por tipo", u.groupby("tipo").total_rayos.sum().to_dict())
act = set(u[u.anyo == 2024].circuito)
baja = c[~c.index.isin(act)]
print("no vistos en 2024:", len(baja), "por tipo", u[u.circuito.isin(baja.index)].groupby("tipo").circuito.nunique().to_dict())
print("mes de última aparición:", baja["max"].dt.to_period("M").astype(str).value_counts().head(8).to_dict())
print("circuitos presentes todos los años 2014-2024:", (u.groupby("circuito").anyo.nunique() == 11).sum())
