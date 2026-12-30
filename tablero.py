"""Tablero: rayos e interrupciones en los circuitos de Caldas.  Uso: streamlit run tablero.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

SAL = Path(__file__).parent / "salidas"
AZUL, GRIS, TINTA, TINTA2, REJA, EJE = "#257de0", "#9c9c9c", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
RAMPA = ["#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
CONF = {"displayModeBar": False}

st.set_page_config(page_title="Rayos y cortes de energía en Caldas", page_icon="⚡", layout="wide")


@st.cache_data
def cargar():
    leer = lambda p: json.loads((SAL / p).read_text())
    return (pd.read_csv(SAL / "tablero/circuitos.csv"), leer("relacion/resultados.json"), leer("relacion/robustez.json"),
            leer("vulnerables/estabilidad.json"), leer("h1/metricas.json"), leer("h3/metricas.json"))


def num(x, d=1):
    return f"{x:,.{d}f}".replace(",", " ").replace(".", ",").replace(" ", ".")


def estilo(f, alto, x="", y=""):
    f.update_layout(height=alto, margin=dict(l=8, r=24, t=36, b=8), separators=",.", plot_bgcolor="#fff", paper_bgcolor="#fff",
                    font=dict(family="system-ui, sans-serif", size=13, color=TINTA),
                    hoverlabel=dict(bgcolor="#fff", bordercolor=EJE, font=dict(color=TINTA)),
                    legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0, title=None))
    f.update_xaxes(title=x, gridcolor=REJA, zeroline=False, linecolor=EJE, tickfont_color=TINTA2, title_font_color=TINTA2)
    f.update_yaxes(title=y, gridcolor=REJA, zeroline=False, linecolor=EJE, tickfont_color=TINTA2, title_font_color=TINTA2, automargin=True)
    return f


def intervalos(etq, v, colores, alto, x, texto):
    """Punto con su margen del 95 %, una fila por elemento."""
    v = np.array(v, float)
    f = go.Figure(go.Scatter(x=v[:, 0], y=etq, mode="markers", showlegend=False, marker=dict(size=11, color=colores),
                             error_x=dict(array=v[:, 2] - v[:, 0], arrayminus=v[:, 0] - v[:, 1], color=TINTA2, thickness=2, width=0),
                             customdata=v[:, 1:], hovertemplate="<b>%{y}</b><br>" + texto + "<extra></extra>"))
    f.add_vline(x=0, line=dict(color=EJE, width=1))
    estilo(f, alto, x).update_yaxes(autorange="reversed", showgrid=False)
    return f


c, rel, rob, est, h1, h3 = cargar()
MED = c.cortes_extra.median()
cons = c[c.consistente]
dia = rel["B. estricto: circuito + mes calendario + usuarios"]["dias_con_rayos"]
muni = rob["D. circuito + municipio-mes | no programados"]["dias_con_rayos"]

st.title("Rayos y cortes de energía en los circuitos de Caldas")
st.caption("Por **Mateo Iglesias**. Proyecto independiente con datos públicos, sin vínculo con la CHEC. Cortes y rayos: octubre de 2014 a enero de 2020.")

a, b, d = st.columns(3)
a.metric("Cortes no programados por cada día más con rayos", f"+{num(dia[0])} %", help=f"Margen del 95 %: {num(dia[1])} % a {num(dia[2])} %. Por usuario y mes.")
b.metric("Lo mismo, entre circuitos del mismo municipio", f"+{num(muni[0])} %", help=f"Margen del 95 %: {num(muni[1])} % a {num(muni[2])} %. Descuenta mejor la lluvia y el viento.")
d.metric("Circuitos más vulnerables de forma consistente", f"{len(cons)} de {len(c)}", help="Superan al circuito típico con 95 % de confianza y también en cada mitad del periodo.")
st.markdown("En los meses con más días de rayos hay más cortes no programados. Es una **asociación**: no demuestra que los rayos causaran esos cortes.")

mapa, rank, res, mod, lim = st.tabs(["Mapa", "Ranking de circuitos", "Rayos y cortes", "Predicción de rayos", "Método y límites"])

with mapa:
    solo = st.toggle(f"Ver solo los {len(cons)} circuitos consistentes", key="solo_mapa")
    m = (cons if solo else c).copy()
    m["peso"] = m.cortes_extra * m.usuarios
    m["linea"] = m.circuito + ": " + m.cortes_extra.map(num) + np.where(m.consistente, "  ● consistente", "")
    s = m.sort_values("cortes_extra", ascending=False).groupby("subestacion").agg(
        lat=("lat", "first"), lon=("lon", "first"), usuarios=("usuarios", "sum"), peso=("peso", "sum"), n=("circuito", "size"),
        lista=("linea", lambda x: "<br>".join(x.head(8)) + (f"<br>y {len(x) - 8} más" if len(x) > 8 else ""))).reset_index()
    s["valor"] = s.peso / s.usuarios
    s = s.sort_values("usuarios", ascending=False)
    tam = 10 + 26 * np.sqrt(s.usuarios / c.groupby("subestacion").usuarios.sum().max())
    st.markdown("**Cortes adicionales por usuario en un mes con 5 días de rayos, frente a uno sin rayos.** Cada punto es una subestación; más oscuro es más vulnerable y más grande, más usuarios.")
    f = go.Figure()
    f.add_trace(go.Scattermap(lat=s.lat, lon=s.lon, mode="markers", marker=dict(size=tam + 4, color="#ffffff"), hoverinfo="skip"))
    f.add_trace(go.Scattermap(lat=s.lat, lon=s.lon, mode="markers",
                              marker=dict(size=tam, color=s.valor, colorscale=RAMPA, cmin=0, cmax=2.5, colorbar=dict(title="Cortes<br>de más", thickness=12, len=.6, outlinewidth=0)),
                              customdata=np.column_stack([s.subestacion, s.valor.map(num), s.usuarios.map(lambda x: num(x, 0)), s.n, s.lista]),
                              hovertemplate="<b>%{customdata[0]}</b><br>Promedio: %{customdata[1]} cortes de más<br>%{customdata[2]} usuarios, %{customdata[3]} circuitos<br><br>%{customdata[4]}<extra></extra>"))
    estilo(f, 600).update_layout(showlegend=False, margin=dict(l=0, r=0, t=0, b=0), map=dict(style="carto-positron", center=dict(lat=(c.lat.min() + c.lat.max()) / 2, lon=(c.lon.min() + c.lon.max()) / 2), zoom=8.1))
    st.plotly_chart(f, width="stretch", config=CONF)
    st.caption("La ubicación es la de la subestación, no el recorrido del circuito. El color promedia sus circuitos según los usuarios.")

with rank:
    x1, x2, x3 = st.columns([2, 1, 1], vertical_alignment="bottom")
    mun = x1.multiselect("Municipio", sorted(c.municipio.unique()), placeholder="Todos")
    n = x2.selectbox("Cuántos mostrar", [15, 25, 50], index=0)
    sc = x3.toggle("Solo consistentes", key="solo_rank")
    v = cons if sc else c
    v = v[v.municipio.isin(mun)] if mun else v
    st.markdown("**Es un grupo prioritario, no un orden exacto.** La línea de cada circuito es su margen del 95 %: donde las líneas se cruzan, el puesto puede cambiar.")
    if v.empty:
        st.info("Ningún circuito cumple estos filtros.")
    else:
        w = v.head(n)
        orden = (w.circuito + " · " + w.municipio).tolist()
        f = go.Figure()
        for es, nom, col in ((True, "Consistente", AZUL), (False, "Menos seguro", GRIS)):
            q = w[w.consistente == es]
            if len(q):
                f.add_trace(go.Scatter(x=q.cortes_extra, y=q.circuito + " · " + q.municipio, name=nom, mode="markers", marker=dict(size=10, color=col),
                                       error_x=dict(array=q.extra_max - q.cortes_extra, arrayminus=q.cortes_extra - q.extra_min, color=col, thickness=2, width=0),
                                       customdata=np.column_stack([q.extra_min, q.extra_max, q.usuarios, q.dias_rayos_mes, q.puesto_min, q.puesto_max]),
                                       hovertemplate="<b>%{y}</b><br>%{x:.1f} cortes de más (%{customdata[0]:.1f} a %{customdata[1]:.1f})<br>%{customdata[2]:,.0f} usuarios<br>%{customdata[3]:.1f} días con rayos al mes<br>Puesto posible: %{customdata[4]:.0f} a %{customdata[5]:.0f}<extra></extra>"))
        f.add_vline(x=MED, line=dict(color=TINTA2, width=1.5, dash="6px,4px"))
        f.add_annotation(x=MED, y=1, yref="paper", yanchor="bottom", xanchor="left", text=f"Circuito típico: {num(MED)}", showarrow=False, font_color=TINTA2)
        estilo(f, 110 + 26 * len(w), "Cortes de más por usuario, mes con 5 días de rayos frente a 0").update_yaxes(categoryorder="array", categoryarray=orden[::-1], showgrid=False)
        f.update_layout(legend=dict(y=1.0 + 30 / (110 + 26 * len(w))), margin=dict(t=64))
        f.update_xaxes(rangemode="tozero")
        st.plotly_chart(f, width="stretch", config=CONF)
        tab = v[["puesto", "circuito", "municipio", "subestacion", "usuarios", "cortes_extra", "extra_min", "extra_max", "puesto_min", "puesto_max", "cortes_mes", "dias_rayos_mes", "consistente"]]
        nombres = ["Puesto", "Circuito", "Municipio", "Subestación", "Usuarios", "Cortes de más", "Margen mín.", "Margen máx.", "Puesto mín.", "Puesto máx.", "Cortes al mes", "Días con rayos al mes", "Consistente"]
        tab = tab.set_axis(nombres, axis=1)
        st.dataframe(tab, hide_index=True, width="stretch", column_config={k: st.column_config.NumberColumn(format="%.1f") for k in ("Cortes de más", "Margen mín.", "Margen máx.", "Cortes al mes", "Días con rayos al mes")}
                     | {k: st.column_config.NumberColumn(format="%d") for k in ("Puesto mín.", "Puesto máx.")})
        st.download_button("Descargar tabla (CSV)", tab.to_csv(index=False).encode("utf-8-sig"), "circuitos_vulnerables.csv", "text/csv")
    st.caption(f"Estabilidad moderada: de los 20 primeros en la primera mitad del periodo, {est['top20_1a_mitad_que_repite']} repiten en la segunda; por azar serían {num(est['esperado_al_azar'], 0)}. "
               "Donde hay pocos días con rayos al mes, la cifra es menos segura.")

with res:
    st.markdown("#### Con más días de rayos, más cortes")
    tr = rel["B por tramos (vs 0 días)"]
    et = {"d_1-2": "1 a 2 días", "d_3-5": "3 a 5 días", "d_6-10": "6 a 10 días", "d_11+": "11 días o más"}
    f = intervalos(list(et.values()), [tr[k] for k in et], AZUL, 280, "Aumento de cortes frente a un mes sin rayos (%)", "+%{x:.0f} % (entre %{customdata[0]:.0f} y %{customdata[1]:.0f})")
    st.plotly_chart(f, width="stretch", config=CONF)
    st.caption("Mismo circuito, descontando lo que afectó a toda la red en cada mes y el número de usuarios. Las líneas son el margen del 95 %.")
    st.markdown("#### ¿Aguanta comparaciones más exigentes?")
    filas = {"Circuito, mes del año y usuarios": rel["A. pedido: circuito + mes del año + usuarios"]["dias_con_rayos"],
             "Mismo mes calendario (principal)": dia, "Mismo municipio y mes": muni,
             "Misma subestación y mes": rob["E. circuito + subestación-mes | no programados"]["dias_con_rayos"],
             "Prueba: cortes programados": rel["CONTROL B: cortes programados"]["dias_con_rayos"],
             "Prueba: rayos del mes siguiente": rel["CONTROL B: rayos del mes siguiente"]["dias_mes_siguiente"]}
    f = intervalos(list(filas), list(filas.values()), [AZUL] * 4 + [GRIS] * 2, 340, "Cambio en los cortes por cada día más con rayos (%)", "%{x:+.1f} % (entre %{customdata[0]:.1f} y %{customdata[1]:.1f})")
    st.plotly_chart(f, width="stretch", config=CONF)
    st.markdown("- **La relación se mantiene, pero se reduce** al comparar circuitos cercanos: parte puede deberse a lluvia o viento.\n"
                "- **En gris, dos pruebas que deberían dar cero.** La del mes siguiente lo cumple. La de cortes programados no: sube un poco, quizá por reparaciones después de tormentas, sin confirmar.")

with mod:
    st.markdown("#### El modelo predice, pero casi no mejora una tabla histórica")
    st.markdown("Si cada día solo se pudiera vigilar el 20 % de los circuitos, ¿qué parte de los casos con rayos quedaría dentro?")
    hz = st.segmented_control("Anticipación", ["1 día", "3 días"], default="1 día") or "1 día"
    h = h1 if hz == "1 día" else h3
    p = {"Elegir al azar": .2, "Donde hubo rayos en el último dato": h["igual_que_ultimo_dato"]["captura_top20"], "Tabla histórica del mes": h["promedio_del_mes"]["captura_top20"], "Modelo": h["modelo"]["captura_top20"]}
    f = go.Figure(go.Bar(x=[100 * x for x in p.values()], y=list(p), orientation="h", width=.5, marker=dict(color=[GRIS] * 3 + [AZUL], cornerradius=4),
                         text=[f"{num(100 * x, 0)} %" for x in p.values()], textposition="outside", cliponaxis=False, hovertemplate="<b>%{y}</b><br>%{x:.1f} %<extra></extra>"))
    estilo(f, 260, "Casos con rayos dentro del 20 % elegido (%)").update_yaxes(autorange="reversed", showgrid=False)
    f.update_xaxes(range=[0, 60])
    st.plotly_chart(f, width="stretch", config=CONF)
    ic = h["IC95_modelo_menos_promedio"]
    st.dataframe(pd.DataFrame({k: [num(h[q]["PR_AUC"], 3), num(h[q]["Brier"], 4)] for k, q in (("Modelo", "modelo"), ("Tabla histórica del mes", "promedio_del_mes"), ("Último dato", "igual_que_ultimo_dato"))},
                              index=["PR-AUC (más alto es mejor)", "Brier, error de la probabilidad (más bajo es mejor)"]), width="stretch")
    if ic["PR_AUC"][0] > 0 and ic["Brier"][1] < 0:
        st.markdown("A 1 día, las probabilidades del modelo son **algo más precisas** que la tabla, pero no elige mejor qué circuitos vigilar.")
    else:
        st.markdown("A 3 días, el modelo **no mejora** la tabla histórica de forma distinguible.")
    st.caption(f"Prueba de enero de 2023 a septiembre de 2024, con {h['circuitos_prueba']} circuitos. Entrenamiento hasta 2021 y ajuste con 2022. No usa pronóstico del clima.")

with lim:
    st.markdown("""
#### Datos
- **Rayos por circuito y día:** datos.gov.co, conjunto `kscf-fk2u`, publicado por la CHEC.
- **Cortes por transformador y mes:** Formato 5 del SUI, Superservicios.
- Se cruzan por el código del circuito. Solo se analizan los de código `23L`, que reúnen el 99,9 % de los usuarios.

#### Método
- Regresión de Poisson con controles por circuito, mes y número de usuarios.
- Para el ranking, cada circuito tiene su propio efecto. Los que tienen datos más inciertos se acercan al promedio de la red.
- **Consistente:** supera al circuito típico con 95 % de confianza y también en cada mitad del periodo.

#### Límites
- **Asociación, no causa.** No se midieron la lluvia, el viento, la vegetación ni el estado de la red.
- **Datos hasta enero de 2020.** La CHEC no aparece en los archivos posteriores del SUI; pudo haber mejorado circuitos desde entonces.
- **Datos mensuales.** No permiten decir si un rayo concreto produjo un corte.
- Los cortes por catástrofes naturales y por la red de alto voltaje se registran aparte y no están en el resultado principal.
- La lista excluye circuitos con menos de 100 usuarios.
""")
