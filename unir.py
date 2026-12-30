"""Une interrupciones (Formato 5) y rayos por circuito y mes -> datos/union_circuito_mes.csv"""
from pathlib import Path
import numpy as np
import pandas as pd

COL = {"Codigo del Circuito o Linea": "circuito", "Codigo del Transformador": "trafo", "Usuarios": "usuarios",
       "Interrupciones No Programadas no Excluidas (inter)": "np_inter", "Interrupciones No Programadas no Excluidas (min)": "np_min",
       "Interrupciones Programadas no Excluidas (inter)": "prog_inter", "Interrupciones Programadas no Excluidas (min)": "prog_min",
       "Catastrofes Naturales (inter)": "catastrofe_inter", "Eventos de Activos del STN y al STR (inter)": "stn_str_inter"}
partes = []
for p in sorted(Path("datos/formato5/chec").glob("*.csv.gz")):
    d = pd.read_csv(p, dtype=str, usecols=list(COL)).rename(columns=COL)
    d["mes"] = p.name[:7]
    partes.append(d)
f = pd.concat(partes, ignore_index=True)
f["circuito"] = f.circuito.str.strip().str.upper()
num = [c for c in COL.values() if c not in ("circuito", "trafo")]
f[num] = f[num].apply(pd.to_numeric)
f["np_usu"], f["np_min_usu"] = f.np_inter * f.usuarios, f.np_min * f.usuarios
u = f.groupby(["circuito", "mes"]).agg(trafos=("trafo", "size"), **{c: (c, "sum") for c in num + ["np_usu", "np_min_usu"]}).reset_index()
# Promedios por usuario: cuántos cortes no programados y cuántos minutos vivió el usuario medio.
u["cortes_por_usuario"] = u.np_usu / u.usuarios
u["minutos_por_usuario"] = u.np_min_usu / u.usuarios
u = u.drop(columns=["np_usu", "np_min_usu"])

r = pd.read_csv("datos/rayos_chec.csv")
r["circuito"] = r.circuito.str.strip().str.upper()
r["mes"] = r.anyo.astype(str) + "-" + r.mes.astype(str).str.zfill(2)
info = r.groupby("circuito").agg(subestacion=("nombre_subestacion", "last"), municipio=("nombre_municipio", "last"), lat=("latitud", "median"), lon=("longitud", "median"))
ry = r.groupby(["circuito", "mes"]).agg(rayos=("total_rayos", "sum"), dias_con_rayos=("dia", "nunique")).reset_index()
t = u.merge(ry, how="left", on=["circuito", "mes"], validate="1:1", indicator=True)
t["en_rayos"] = t.circuito.isin(info.index)
# Sin registro = cero, solo si el circuito existe en la fuente de rayos; si no, queda vacío.
for c in ("rayos", "dias_con_rayos"):
    t.loc[t.en_rayos, c] = t.loc[t.en_rayos, c].fillna(0)
t = t.merge(info, how="left", left_on="circuito", right_index=True, validate="m:1")
t["clase"] = t.circuito.str.extract(r"^.{3}(\d{2}[A-Z])\d{2}$")[0]

assert not t.duplicated(["circuito", "mes"]).any()
assert t.trafos.sum() == len(f) and np.isclose(t.np_inter.sum(), f.np_inter.sum()) and np.isclose(t.np_min.sum(), f.np_min.sum())
rm = ry[ry.mes.isin(u.mes)]
assert t.rayos.sum() == rm[rm.circuito.isin(u.circuito)].merge(u[["circuito", "mes"]]).rayos.sum()
print(f"{len(t):,} filas circuito-mes | {t.circuito.nunique()} circuitos | {t.mes.nunique()} meses: {t.mes.min()} a {t.mes.max()}")
print("circuito-mes con rayos:", f"{(t.rayos > 0).mean():.1%}", "| sin equivalente en rayos:", t[~t.en_rayos].circuito.unique().tolist())
print("rayos del periodo incluidos:", f"{t.rayos.sum() / rm.rayos.sum():.1%}", "| usuarios en 23L:", f"{t[t.clase == '23L'].usuarios.sum() / t.usuarios.sum():.2%}")
s = t[t.clase == "23L"]
n = s.groupby("circuito").mes.nunique()
print(f"23L: {len(s):,} filas, {len(n)} circuitos, {(n == t.mes.nunique()).sum()} con todos los meses; circuito-mes con rayos {(s.rayos > 0).mean():.1%}")
print(s.assign(a=s.mes.str[:4]).groupby("a").agg(meses=("mes", "nunique"), circuitos=("circuito", "nunique"), rayos=("rayos", "sum"), dias=("dias_con_rayos", "sum")).to_string())
print("vacíos:", t.isna().sum()[lambda x: x > 0].to_dict())
print("cortes por catástrofe natural / STN-STR (suma):", t.catastrofe_inter.sum(), t.stn_str_inter.sum(), "| no programados:", t.np_inter.sum())
t.drop(columns="_merge").to_csv("datos/union_circuito_mes.csv", index=False)
