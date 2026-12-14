"""
03_particion_70_30.py
---------------------
Paso 3: el método más simple, UNA sola partición.

Qué hace:
  - Separa al azar 70 % de los hogares para entrenar y 30 % para validar.
  - Ajusta polinomios de grado 1 a 10 y mide el error (MSE) en ambos grupos.
  - Repite la partición con otras 5 semillas para ver que
    "otra partición da otro error" (como en las diapositivas).
"""

import sys
from pathlib import Path

try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
except NameError:
    sys.path.insert(0, str(Path.cwd() / "codigo"))

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

import config as cfg

X, y, grupos, tabla = cfg.cargar_datos_modelo()


def evaluar_particion(semilla):
    """Hace una partición 70/30 y devuelve el error de cada grado."""
    X_ent, X_val, y_ent, y_val = train_test_split(
        X, y, test_size=0.30, random_state=semilla)
    filas = []
    for grado in cfg.GRADOS:
        modelo = cfg.crear_modelo(grado).fit(X_ent, y_ent)  # aprende SOLO con el 70 %
        filas.append({
            "semilla": semilla,
            "grado": grado,
            "mse_entrenamiento": mean_squared_error(y_ent, modelo.predict(X_ent)),
            "mse_validacion": mean_squared_error(y_val, modelo.predict(X_val)),
        })
    return pd.DataFrame(filas), len(y_ent), len(y_val)


# --- Partición principal (semilla 42) ---------------------------
resultado, n_ent, n_val = evaluar_particion(cfg.SEMILLA)
resultado.to_csv(cfg.RESULTADOS / "particion_70_30_por_grado.csv", index=False)
grado_7030 = cfg.mejor_grado(resultado)

print(f"Entrenamiento: {n_ent} hogares | Validación: {n_val} hogares\n")
print(resultado[["grado", "mse_entrenamiento", "mse_validacion"]]
      .round(4).to_string(index=False))
print(f"\nMejor grado con una sola partición 70/30: {grado_7030}")

# ¿Por qué el grado 10 tiene un error tan grande en esta partición?
X_ent, X_val, y_ent, y_val = train_test_split(X, y, test_size=0.30, random_state=cfg.SEMILLA)
modelo10 = cfg.crear_modelo(10).fit(X_ent, y_ent)
errores10 = (y_val - modelo10.predict(X_val)) ** 2
peor = errores10.argmax()
print(f"\nGrado 10: el hogar con peor error tiene un ingreso de S/ "
      f"{np.exp(X_val[peor, 0]):,.0f} por persona, pero el mayor ingreso visto en "
      f"entrenamiento fue S/ {np.exp(X_ent.max()):,.0f}.")
print(f"Ese solo hogar explica el {100 * errores10[peor] / errores10.sum():.0f} % "
      "del error del grado 10 (el polinomio 'se dispara' fuera de los datos).")

# --- Otra partición, otro error ---------------------------------
otras = []
for semilla in [1, 2, 3, 4, 5]:
    res, _, _ = evaluar_particion(semilla)
    fila = res[res["grado"] == grado_7030].iloc[0]
    otras.append({
        "semilla": semilla,
        f"mse_validacion_grado_{grado_7030}": fila["mse_validacion"],
        "mejor_grado_en_esta_particion": cfg.mejor_grado(res),
    })
otras = pd.DataFrame(otras)
otras.to_csv(cfg.RESULTADOS / "particion_70_30_otras_semillas.csv", index=False)

print(f"\nMisma idea, otras 5 particiones al azar (grado {grado_7030}):")
print(otras.round(4).to_string(index=False))
col = f"mse_validacion_grado_{grado_7030}"
print(f"El error cambia entre {otras[col].min():.3f} y {otras[col].max():.3f} "
      "solo por cambiar qué hogares caen en el 30 %.")
