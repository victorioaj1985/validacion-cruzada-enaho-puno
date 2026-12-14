"""
06_elegir_k_y_loocv.py
----------------------
Paso 6: ¿cuántos pliegues usar? y "dejar uno fuera" (LOOCV, k = n).

Qué hace:
  - Para el grado elegido por K-Fold 5, estima el error con
    k = 2, 3, 5, 10, 20 y 50, repitiendo cada k con 10 semillas distintas.
    Así se ve cuánto cambia la estimación (variabilidad) y cuánto cuesta (k ajustes).
  - Hace LOOCV (Leave-One-Out): cada hogar se valida solo una vez y el modelo
    se entrena con los otros 1 078. Son 1 079 ajustes por grado.
"""

import sys
import time
from pathlib import Path

try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
except NameError:
    sys.path.insert(0, str(Path.cwd() / "codigo"))

import pandas as pd
from sklearn.model_selection import KFold, LeaveOneOut, cross_val_score

import config as cfg

X, y, grupos, tabla = cfg.cargar_datos_modelo()
n = len(y)
grado = cfg.mejor_grado(pd.read_csv(cfg.RESULTADOS / "kfold5_por_grado.csv"))

# --- 1. Elegir k --------------------------------------------------
filas = []
for k in (2, 3, 5, 10, 20, 50):
    for semilla in range(10):
        cv = KFold(n_splits=k, shuffle=True, random_state=semilla)
        mse = -cross_val_score(cfg.crear_modelo(grado), X, y, cv=cv,
                               scoring="neg_mean_squared_error").mean()
        filas.append({"k": k, "semilla": semilla, "mse_cv": mse, "ajustes": k})
elegir_k = pd.DataFrame(filas)

# --- 2. LOOCV para los 10 grados ----------------------------------
inicio = time.time()
loo, _ = cfg.evaluar_por_grado(LeaveOneOut(), X, y)
loo.to_csv(cfg.RESULTADOS / "loocv_por_grado.csv", index=False)
segundos = time.time() - inicio

mse_loo = loo.loc[loo["grado"] == grado, "mse_validacion"].item()
elegir_k = pd.concat([elegir_k, pd.DataFrame(
    [{"k": n, "semilla": -1, "mse_cv": mse_loo, "ajustes": n}])], ignore_index=True)
elegir_k.to_csv(cfg.RESULTADOS / "elegir_k.csv", index=False)

resumen_k = (elegir_k.groupby("k")["mse_cv"]
             .agg(promedio="mean", minimo="min", maximo="max").reset_index())
resumen_k["rango"] = resumen_k["maximo"] - resumen_k["minimo"]
resumen_k["ajustes_por_grado"] = resumen_k["k"]
resumen_k.to_csv(cfg.RESULTADOS / "elegir_k_resumen.csv", index=False)

print(f"Error de validación cruzada del grado {grado} según k (10 semillas por k):")
print(resumen_k.round(4).to_string(index=False))
print(f"\nLOOCV (k = n = {n}): {n} ajustes por grado, {10 * n:,} en total "
      f"({segundos:.0f} segundos)")
print(loo[["grado", "mse_entrenamiento", "mse_validacion"]].round(4).to_string(index=False))
simple, limite = cfg.grado_un_error_estandar(loo)
print(f"Mejor grado con LOOCV: {cfg.mejor_grado(loo)}   |   "
      f"Regla de 1 error estándar: grado {simple}")
