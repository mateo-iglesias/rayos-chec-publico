"""Descarga el Formato 5 del SUI (oct-2014 en adelante) y guarda solo las filas de la CHEC.

El servidor no envía su certificado intermedio. Se descarga aparte y se valida contra
las raíces del sistema: la verificación TLS nunca se desactiva.
"""
import re
import ssl
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

BASE = "https://sui.superservicios.gov.co"
PAGINA = BASE + "/datos-abiertos/energia/energia-formato-5-informacion-de-transformadores"
INTERMEDIO = "http://cacerts.digicert.com/VerokeyVerifiedBusinessG2.crt"
SAL = Path("datos/formato5/chec")
TMP = Path("datos/formato5/tmp")
CHEC = "502"


def contexto():
    ctx = ssl.create_default_context()
    b = urllib.request.urlopen(INTERMEDIO, timeout=30).read()
    ctx.load_verify_locations(cadata=b if b[:1] == b"\x30" else b.decode())
    # Exige llegar a una raíz del sistema: el intermedio solo no basta.
    ctx.verify_flags &= ~ssl.VERIFY_X509_PARTIAL_CHAIN
    return ctx


def leer(z):
    with zipfile.ZipFile(z) as f:
        malo = f.testzip()
        n = [x for x in f.namelist() if x.lower().endswith((".csv", ".txt"))]
        if malo or len(n) != 1:
            raise ValueError(f"zip inesperado: dañado={malo}, contenido={f.namelist()}")
        with f.open(n[0]) as h:
            cab = h.readline()
        sep = max(b",;|\t", key=cab.count)
        for enc in ("utf-8", "latin-1"):
            try:
                total, partes = 0, []
                with f.open(n[0]) as h:
                    for c in pd.read_csv(h, sep=chr(sep), dtype=str, encoding=enc, chunksize=100_000, keep_default_na=False):
                        # En 2021 cambian los encabezados.
                        c.columns = c.columns.str.strip().str.replace("IDENTIFICADOR_EMPRESA", "ID_EMPRESA").str.replace("ARE_ESP_NOMBRE", "EMPRESA")
                        total += len(c)
                        partes.append(c[(c.ID_EMPRESA.str.strip() == CHEC) | c.EMPRESA.str.contains("CALDAS|CHEC", case=False)])
                return total, pd.concat(partes)
            except UnicodeDecodeError:
                continue


def mes(ctx, a, m, url):
    dest = SAL / f"{a}-{m:02d}.csv.gz"
    if dest.exists():
        return f"{a}-{m:02d} ya estaba"
    z = TMP / f"{a}-{m:02d}.zip"
    try:
        for i in range(3):
            try:
                with urllib.request.urlopen(BASE + url, timeout=90, context=ctx) as r:
                    z.write_bytes(r.read())
                break
            except OSError:
                if i == 2:
                    raise
                time.sleep(3)
        total, d = leer(z)
        if d.empty:
            return f"{a}-{m:02d} total={total} SIN CHEC (ni por código ni por nombre)"
        d.to_csv(TMP / dest.name, index=False)
        (TMP / dest.name).rename(dest)
        return f"{a}-{m:02d} total={total} chec={len(d)} cols={d.shape[1]} ANO={d.ANO.unique().tolist()} PERIODO={d.PERIODO.unique().tolist()}"
    except Exception as e:
        return f"{a}-{m:02d} ERROR {type(e).__name__}: {e}"
    finally:
        z.unlink(missing_ok=True)


if __name__ == "__main__":
    SAL.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(exist_ok=True)
    ctx = contexto()
    html = urllib.request.urlopen(PAGINA, timeout=60, context=ctx).read().decode("utf-8", "replace")
    enl = {(int(a), int(m)): u for u, m, a in re.findall(r'href="([^"]*442_M_(\d+)_(\d{4})[^"]*)"', html)}
    enl = {k: u for k, u in sorted(enl.items()) if k >= (2014, 10)}
    print(len(enl), "meses", flush=True)
    with ThreadPoolExecutor(4) as ex:
        for s in ex.map(lambda k: mes(ctx, *k, enl[k]), enl):
            print(s, flush=True)
