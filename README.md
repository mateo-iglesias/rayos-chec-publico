# Rayos y cortes de energía en los circuitos de Caldas

¿Hay más cortes de energía en los meses con más rayos? ¿Qué circuitos son más vulnerables? ¿Se puede anticipar dónde caerán?

Análisis de los circuitos eléctricos de la zona de Caldas, Colombia, con datos abiertos.

**Página web:** [rayos.mekanoplus.tech](https://rayos.mekanoplus.tech/)

**Autor:** Mateo Iglesias

> **Proyecto independiente con datos públicos.** No está afiliado a la CHEC ni cuenta con su respaldo.

## Resultados en breve

- **Más rayos, más cortes.** Por cada día adicional con rayos en el mes, los cortes no programados por usuario son un **4,3 % más altos** (IC 95 %: 3,2 a 5,4). Entre circuitos del mismo municipio, el aumento es de **1,9 %** (1,3 a 2,6).
- **24 de 199 circuitos** son más vulnerables que el circuito típico de forma consistente.
- **Predecir los rayos es difícil con solo su historia.** El modelo mejora poco a una tabla de promedios históricos a 1 día, y no la mejora a 3 días.

Los resultados muestran **asociación, no causa**: los rayos suelen llegar con lluvia y viento, que aquí no se midieron.

## Problema

Una empresa de energía no puede reforzar todos sus circuitos a la vez. Saber dónde los días con rayos vienen acompañados de más cortes ayuda a decidir qué revisar primero.

## Datos

| Fuente | Contenido | Periodo usado |
|---|---|---|
| [Rayos por Circuito](https://www.datos.gov.co/d/kscf-fk2u), datos.gov.co | Rayos por circuito y día, 198.534 filas | oct. 2014 a sep. 2024 |
| [Formato 5 del SUI](https://sui.superservicios.gov.co/datos-abiertos/energia/energia-formato-5-informacion-de-transformadores), Superservicios | Cortes y usuarios por transformador y mes | oct. 2014 a ene. 2020 |

Se unen por el código del circuito: entre el 98,6 % y el 99,7 % de los circuitos coincide, según el mes. El análisis usa los circuitos con código `23L`, que reúnen el 99,9 % de los usuarios.

Los datos crudos no están en el repositorio; los programas los descargan.

## Método

**Relación entre rayos y cortes.** Regresión de Poisson sobre los cortes no programados por usuario, con controles por circuito, mes y número de usuarios. Los errores se agrupan por circuito y por mes.

**Circuitos vulnerables.** Cada circuito tiene su propio efecto. Los inciertos se acercan al promedio de la red (*empirical Bayes*) y los márgenes se obtienen remuestreando bloques de tres meses. La medida es cuántos cortes más por usuario se esperan en un mes con 5 días de rayos frente a uno sin rayos.

**Predicción de rayos.** LightGBM, entrenado hasta 2021, ajustado con 2022 y probado con 2023-2024. La separación es por fecha y `prueba_fuga.py` comprueba que no se use información del futuro.

## Resultados

### Rayos y cortes

| Días con rayos en el mes | Aumento de cortes frente a un mes sin rayos | IC 95 % |
|---|---|---|
| 1 a 2 | +15 % | 5 a 25 |
| 3 a 5 | +28 % | 16 a 42 |
| 6 a 10 | +41 % | 25 a 58 |
| 11 o más | +75 % | 50 a 103 |

El resultado se mantiene en 2014-2017, en 2018-2020, sin 2019 y sin los circuitos o meses extremos. Los rayos del mes siguiente no se asocian con los cortes, como se espera.

Una prueba no salió limpia: los cortes **programados** también suben un 1,9 % (0,2 a 3,6). Al comparar dentro del mismo municipio ya no se distingue de cero.

### Circuitos vulnerables

En el circuito típico se esperan 0,9 cortes más por usuario. En los primeros de la lista, entre 2 y 3. Está completa en [`salidas/vulnerables/circuitos.csv`](salidas/vulnerables/circuitos.csv).

Es un **grupo prioritario, no un orden exacto**: de los 20 primeros en la primera mitad del periodo, 7 repiten en la segunda (por azar serían 2).

### Predicción de rayos

| | PR-AUC 1 día | Brier 1 día | Captura 1 día | PR-AUC 3 días | Brier 3 días | Captura 3 días |
|---|---|---|---|---|---|---|
| Modelo | 0,430 | 0,1175 | 45,7 % | 0,399 | 0,1208 | 45,7 % |
| Promedio histórico del mes | 0,399 | 0,1210 | 45,8 % | 0,399 | 0,1210 | 45,8 % |
| Igual que el último dato | 0,241 | 0,2156 | 31,2 % | 0,215 | 0,2328 | 29,3 % |

*Captura*: parte de los casos con rayos que cae en el 20 % de circuitos con mayor riesgo de cada día. *PR-AUC*: más alto es mejor. *Brier*: más bajo es mejor.

A 1 día, las probabilidades del modelo son algo más precisas, pero no elige mejor qué circuitos vigilar.

## Límites

- **Asociación, no causa.** No se midieron la lluvia, el viento, la vegetación ni el estado de la red.
- **Los cortes terminan en enero de 2020.** La empresa no aparece en los archivos posteriores del SUI; la red pudo cambiar desde entonces.
- **Datos mensuales.** No permiten decir si un rayo concreto produjo un corte.
- Los cortes por catástrofes naturales y por la red de alto voltaje se registran aparte y no están en el resultado principal.
- La fuente de rayos solo lista días con rayos; en circuitos activos, un día sin registro se toma como cero.
- Hay 250 pares circuito-día repetidos a fin de mes. Se suman, bajo la hipótesis no confirmada de que son un día repartido en dos cargas.
- Las coordenadas son de la subestación, no del recorrido del circuito.

## Ver el tablero

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    streamlit run tablero.py

Funciona con los resultados incluidos, sin descargar los datos crudos.

## Repetir el análisis

    python rayos_chec.py                # descarga los rayos; modelo a 1 día
    python rayos_chec.py --horizonte 3  # modelo a 3 días
    python calidad_datos.py             # calidad de los datos de rayos
    python prueba_fuga.py               # comprueba que no se use el futuro
    python descargar_formato5.py        # descarga los cortes (unos minutos)
    python cruce_circuitos.py           # coincidencia de códigos
    python unir.py                      # une cortes y rayos
    python relacion.py                  # rayos y cortes
    python relacion_robustez.py         # comparaciones más exigentes
    python vulnerables.py               # circuitos vulnerables
    python preparar_tablero.py          # datos del tablero
    python prueba_tablero.py            # prueba del tablero
