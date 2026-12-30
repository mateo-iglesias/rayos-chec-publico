"""Cruza los circuitos de la CHEC en el Formato 5 (octubre de 2017) con los de rayos."""
import pandas as pd

F5 = "datos/formato5/chec/2017-10.csv.gz"
CIR, TRA, USU = "Codigo del Circuito o Linea", "Codigo del Transformador", "Usuarios"
NP, NPM = "Interrupciones No Programadas no Excluidas (inter)", "Interrupciones No Programadas no Excluidas (min)"

f = pd.read_csv(F5, dtype={CIR: str, TRA: str}, low_memory=False)
f = f[f.ID_EMPRESA == 502].copy()
print("empresa:", f.EMPRESA.unique(), "| mercado:", f.MERCADO.value_counts().to_dict())
print("filas", len(f), "| transformadores", f[TRA].nunique(), "| repetidos", f[TRA].duplicated().sum(), "| circuito vacío", f[CIR].isna().sum())
f["cir"] = f[CIR].fillna("").str.strip().str.upper()
print("códigos que cambian al limpiar:", (f.cir != f[CIR]).sum())
for c in (USU, NP, NPM):
    f[c] = pd.to_numeric(f[c], errors="coerce")
print(f[[USU, NP, NPM]].describe().round(1).to_string(), "\nnulos", f[[USU, NP, NPM]].isna().sum().to_dict())

r = pd.read_csv("datos/rayos_chec.csv")
r["cir"] = r.circuito.str.strip().str.upper()
r["mes_abs"] = r.anyo * 12 + r.mes
oct17 = 2017 * 12 + 10
todos = set(r.cir)
cerca = set(r[r.mes_abs.between(oct17 - 6, oct17 + 6)].cir)
mes = set(r[r.mes_abs == oct17].cir)

g = f.groupby("cir").agg(trafos=(TRA, "size"), usuarios=(USU, "sum"), inter=(NP, "sum"), minutos=(NPM, "sum"))
L = r"[A-Z0-9]{3}\d{2}L\d{2}"
for nombre, s in {"rayos, cualquier fecha": todos, "rayos, 6 meses antes o después": cerca, "rayos, octubre de 2017": mes}.items():
    ok = g.index.isin(s)
    print(f"\n{nombre} ({len(s)} circuitos)")
    print(f"  Formato 5 -> rayos: {ok.sum()} de {len(g)} = {ok.mean():.1%} | ponderado:", (g[ok].sum() / g.sum()).round(4).to_dict())
    sl = {x for x in s if pd.Series([x]).str.fullmatch(L)[0]}
    print(f"  rayos -> Formato 5: {len(s & set(g.index))} de {len(s)} = {len(s & set(g.index)) / len(s):.1%} | solo tipo L: {len(sl & set(g.index))} de {len(sl)} = {len(sl & set(g.index)) / len(sl):.1%}")
rl = r[r.anyo == 2017]
print("\nrayos de 2017 en circuitos que coinciden:", round(rl[rl.cir.isin(g.index)].total_rayos.sum() / rl.total_rayos.sum(), 4))
print("tipo de código en Formato 5:", g.index.to_series().str.extract(r"^[A-Z0-9]{3}\d{2}([A-Z])\d{2}$")[0].fillna("otro").value_counts().to_dict())
print("\nNO coinciden, Formato 5 (nunca en rayos):\n", g[~g.index.isin(todos)].sort_values("usuarios", ascending=False).head(25).to_string())
fr = r[(r.mes_abs == oct17) & ~r.cir.isin(g.index)].groupby("cir").agg(dias=("dia", "nunique"), rayos=("total_rayos", "sum"), sub=("nombre_subestacion", "last"))
print("\nNO coinciden, rayos de octubre de 2017:", len(fr), "\n", fr.sort_values("rayos", ascending=False).head(25).to_string())

print("\n--- POR NÚMERO DEL CÓDIGO (PSV-23-L13) ---")
x = r[r.anyo == 2017].groupby("cir").total_rayos.sum().to_frame("rayos")
x["num"] = x.index.to_series().str.extract(r"^[A-Z0-9]{3}(\d{2})[A-Z]\d{2}$")[0].fillna("otro")
x["tipo"] = x.index.to_series().str.extract(r"^[A-Z0-9]{3}\d{2}([A-Z])\d{2}$")[0].fillna("otro")
x["coincide"] = x.index.isin(g.index)
print("Rayos 2017:\n", x.groupby(["num", "tipo"]).agg(circuitos=("coincide", "size"), coinciden=("coincide", "sum"), rayos=("rayos", "sum")).to_string())
g["num"] = g.index.to_series().str.extract(r"^[A-Z0-9]{3}(\d{2})[A-Z]\d{2}$")[0].fillna("otro")
g["tipo"] = g.index.to_series().str.extract(r"^[A-Z0-9]{3}\d{2}([A-Z])\d{2}$")[0].fillna("otro")
print("Formato 5:\n", g.groupby(["num", "tipo"]).agg(circuitos=("trafos", "size"), trafos=("trafos", "sum"), usuarios=("usuarios", "sum")).to_string())
