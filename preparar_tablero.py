"""Junta en un archivo pequeño lo que necesita el tablero, para que no dependa de los datos crudos."""
import pandas as pd

TILDES = {"Belen de Umbria": "Belén de Umbría", "Chinchina": "Chinchiná", "Mistrato": "Mistrató", "Pacora": "Pácora",
          "Quinchia": "Quinchía", "Samana": "Samaná", "San Jose": "San José", "Supia": "Supía", "Tado": "Tadó", "Villamaria": "Villamaría"}
r = pd.read_csv("salidas/vulnerables/circuitos.csv")
t = pd.read_csv("datos/union_circuito_mes.csv", usecols=["circuito", "lat", "lon"])
r = r.merge(t.groupby("circuito").last(), left_on="circuito", right_index=True, validate="1:1")
for c in ("municipio", "subestacion"):
    r[c] = r[c].str.title().str.replace(" De ", " de ").replace(TILDES)
assert r[["lat", "lon"]].notna().all().all()
r.to_csv("salidas/tablero/circuitos.csv", index=False)
print(len(r), "circuitos,", r.subestacion.nunique(), "subestaciones")
