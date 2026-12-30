from streamlit.testing.v1 import AppTest
a = AppTest.from_file("tablero.py", default_timeout=40).run()
assert not a.exception, a.exception
print([(m.label, m.value) for m in a.metric])
for k in ("solo_mapa", "solo_rank"):
    a.toggle(key=k).set_value(True)
a.multiselect[0].set_value(["Samaná"]).run()
assert not a.exception and set(a.dataframe[0].value.Municipio) == {"Samaná"} and a.dataframe[0].value.Consistente.all()
print("Samaná consistentes:", len(a.dataframe[0].value))
a.multiselect[0].set_value(["Tadó"]).run()
assert not a.exception and a.info
print("filtros y caso vacío: bien")
