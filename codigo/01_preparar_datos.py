"""
01_preparar_datos.py
--------------------
Paso 1 del proceso: obtener y limpiar los datos.

Qué hace:
  a) Si tienes el archivo NACIONAL de la Sumaria 2025 del INEI en
     datos/crudos/Sumaria-2025.csv (o .dta), extrae solo los hogares de Puno
     y los guarda en datos/crudos/sumaria-2025-puno.csv.
     (Si no lo tienes, no pasa nada: el repositorio ya trae ese archivo.)
  b) Lee los hogares de Puno, calcula el ingreso y el gasto MENSUAL POR
     PERSONA, les aplica logaritmo y guarda la base lista para el modelo en
     datos/procesados/puno_gasto_ingreso.csv.
  c) Comprueba que los datos estén bien: llaves únicas y la pobreza de Puno
     (debe salir 37,5 %, la cifra oficial del INEI para 2025).
"""

import sys
from pathlib import Path

try:  # para poder importar config.py desde la carpeta codigo/
    sys.path.insert(0, str(Path(__file__).resolve().parent))
except NameError:
    sys.path.insert(0, str(Path.cwd() / "codigo"))

import numpy as np
import pandas as pd

import config as cfg


# ---------------------------------------------------------------
# Funciones para leer los archivos del INEI (CSV o Stata)
# ---------------------------------------------------------------
def detectar_formato_csv(ruta):
    """Averigua la codificación y el separador de un CSV del INEI."""
    for codificacion in ("utf-8", "latin-1"):
        try:
            with open(ruta, encoding=codificacion) as f:
                cabecera = f.readline()
            break
        except UnicodeDecodeError:
            continue
    separador = ";" if cabecera.count(";") > cabecera.count(",") else ","
    decimal = "," if separador == ";" else "."
    return codificacion, separador, decimal


def leer_sumaria(ruta):
    """Lee la Sumaria (CSV o .dta) y pone los nombres de columna en MAYÚSCULAS."""
    ruta = Path(ruta)
    texto = {"CONGLOME": str, "VIVIENDA": str, "HOGAR": str, "UBIGEO": str}
    if ruta.suffix.lower() == ".dta":
        tabla = pd.read_stata(ruta, convert_categoricals=False)
    else:
        codificacion, separador, decimal = detectar_formato_csv(ruta)
        tabla = pd.read_csv(ruta, sep=separador, decimal=decimal,
                            encoding=codificacion, dtype=str)
    tabla.columns = [c.upper() for c in tabla.columns]
    for col in texto:
        tabla[col] = tabla[col].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    tabla["UBIGEO"] = tabla["UBIGEO"].str.zfill(6)
    return tabla


def extraer_puno_del_archivo_nacional():
    """Copia las filas de Puno del archivo nacional, sin cambiar nada."""
    nacional = cfg.ARCHIVO_NACIONAL
    if not nacional.exists() and nacional.with_suffix(".dta").exists():
        nacional = nacional.with_suffix(".dta")
    if not nacional.exists():
        print("No hay archivo nacional en datos/crudos/ -> uso el archivo de Puno "
              "que ya viene en el repositorio.")
        return

    if nacional.suffix.lower() == ".csv":
        # Filtrado línea por línea: las filas de Puno quedan EXACTAMENTE
        # como vienen del INEI (mismo separador, decimales y codificación).
        codificacion, separador, _ = detectar_formato_csv(nacional)
        with open(nacional, encoding=codificacion, newline="") as f:
            lineas = f.read().splitlines(keepends=True)
        cabecera = lineas[0]
        nombres = [c.strip().strip('"').upper() for c in cabecera.split(separador)]
        pos = nombres.index("UBIGEO")
        puno = [l for l in lineas[1:]
                if l.split(separador)[pos].strip().strip('"').zfill(6).startswith(cfg.CODIGO_PUNO)]
        with open(cfg.ARCHIVO_PUNO_CRUDO, "w", encoding=codificacion, newline="") as f:
            f.write(cabecera)
            f.writelines(puno)
        print(f"Archivo nacional: {len(lineas) - 1:,} hogares. "
              f"Hogares de Puno extraídos: {len(puno):,}")
    else:  # archivo .dta de Stata
        tabla = leer_sumaria(nacional)
        puno = tabla[tabla["UBIGEO"].str.startswith(cfg.CODIGO_PUNO)]
        puno.to_csv(cfg.ARCHIVO_PUNO_CRUDO, sep=";", decimal=",", index=False,
                    encoding="latin-1")
        print(f"Archivo nacional: {len(tabla):,} hogares. "
              f"Hogares de Puno extraídos: {len(puno):,}")


# ---------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------
extraer_puno_del_archivo_nacional()

crudo = leer_sumaria(cfg.ARCHIVO_PUNO_CRUDO)
print(f"\nArchivo de Puno: {len(crudo):,} filas y {crudo.shape[1]} columnas")

# Nos quedamos solo con las columnas que vamos a usar
columnas = ["CONGLOME", "VIVIENDA", "HOGAR", "UBIGEO", "MES", "ESTRATO",
            "MIEPERHO", "INGHOG2D", "GASHOG2D", "LINEA", "POBREZA", "FACTOR07"]
base = crudo[columnas].copy()
for col in ["ESTRATO", "MIEPERHO", "INGHOG2D", "GASHOG2D", "LINEA", "POBREZA", "FACTOR07"]:
    base[col] = pd.to_numeric(base[col].astype(str).str.replace(",", "."), errors="coerce")

# --- Comprobaciones de calidad ---------------------------------
llaves = ["CONGLOME", "VIVIENDA", "HOGAR"]
assert not base.duplicated(llaves).any(), "Hay hogares repetidos"
assert base[columnas].notna().all().all(), "Hay valores vacíos"

# INGHOG2D y GASHOG2D son ANUALES y del hogar entero.
# Los pasamos a MENSUAL y POR PERSONA (como hace el INEI para medir pobreza).
base["ingreso_pc"] = base["INGHOG2D"] / (12 * base["MIEPERHO"])
base["gasto_pc"] = base["GASHOG2D"] / (12 * base["MIEPERHO"])

# Pobreza ponderada por personas: debe dar la cifra oficial (37,5 %)
peso = base["FACTOR07"] * base["MIEPERHO"]
pobreza = (peso * (base["POBREZA"] <= 2)).sum() / peso.sum()
print(f"Pobreza monetaria en Puno 2025 (calculada): {100 * pobreza:.1f} %  "
      f"(cifra oficial del INEI: 37,5 %)")

# El logaritmo solo existe para valores positivos
sin_log = (base["ingreso_pc"] <= 0) | (base["gasto_pc"] <= 0)
print(f"Hogares con ingreso o gasto <= 0 (se eliminan): {sin_log.sum()}")
base = base[~sin_log].copy()

# Logaritmos: hacen que los ingresos muy altos no dominen el ajuste
base["log_ingreso_pc"] = np.log(base["ingreso_pc"])
base["log_gasto_pc"] = np.log(base["gasto_pc"])

base.to_csv(cfg.ARCHIVO_MODELO, index=False, encoding="utf-8")

print(f"\nBase para el modelo: {len(base):,} hogares")
print(f"  Conglomerados (grupos): {base['CONGLOME'].nunique()}")
print(f"  Distritos: {base['UBIGEO'].nunique()}   "
      f"Provincias: {base['UBIGEO'].str[:4].nunique()}")
print(f"Guardada en: {cfg.ARCHIVO_MODELO.relative_to(cfg.RAIZ)}")
