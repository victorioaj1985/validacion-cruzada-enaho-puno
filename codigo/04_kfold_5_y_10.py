"""
04_kfold_5_y_10.py
------------------
Paso 4: validación cruzada de k pliegues (K-Fold) con k = 5 y k = 10.

Qué hace:
  - Divide los hogares en k grupos (pliegues). Cada pliegue se usa una vez
    para validar mientras los otros k-1 entrenan. El error final es el
    PROMEDIO de los k errores.
  - Lo hace para los grados 1 a 10 y elige el grado con menor error.
  - Comprueba qué tan estable es esa elección si cambiamos la semilla.
  - Comprobación opcional: compara el Pipeline con una versión "con fuga".
"""

import sys
from pathlib import Path

try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
except NameError:
    sys.path.insert(0, str(Path.cwd() / "codigo"))

import pandas as pd
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import StandardScaler

import config as cfg

X, y, grupos, tabla = cfg.cargar_datos_modelo()

for k in (5, 10):
    cv = KFold(n_splits=k, shuffle=True, random_state=cfg.SEMILLA)
    resumen, por_pliegue = cfg.evaluar_por_grado(cv, X, y)
    resumen.to_csv(cfg.RESULTADOS / f"kfold{k}_por_grado.csv", index=False)
    por_pliegue.to_csv(cfg.RESULTADOS / f"kfold{k}_errores_por_pliegue.csv", index=False)

    mejor = cfg.mejor_grado(resumen)
    simple, limite = cfg.grado_un_error_estandar(resumen)
    print(f"===== K-Fold con k = {k}  ({k} ajustes por grado) =====")
    print(resumen[["grado", "mse_entrenamiento", "mse_validacion", "de_validacion"]]
          .round(4).to_string(index=False))
    print(f"Mejor grado (menor error de validación): {mejor}")
    print(f"Regla de 1 error estándar (límite {limite:.4f}): grado {simple}")
    if k == 5:
        errores = por_pliegue[por_pliegue["grado"] == mejor]["mse_validacion"]
        print(f"Errores de los 5 pliegues (grado {mejor}): "
              + ", ".join(f"{e:.3f}" for e in errores)
              + f"  ->  promedio CV = {errores.mean():.3f}")
    print()

# --- ¿Es estable la elección? Repetimos K-Fold 5 con 20 semillas ---
ganadores = []
for semilla in range(20):
    cv = KFold(n_splits=5, shuffle=True, random_state=semilla)
    resumen, _ = cfg.evaluar_por_grado(cv, X, y)
    ganadores.append({"semilla": semilla, "mejor_grado": cfg.mejor_grado(resumen)})
ganadores = pd.DataFrame(ganadores)
ganadores.to_csv(cfg.RESULTADOS / "kfold5_estabilidad_semillas.csv", index=False)
conteo = ganadores["mejor_grado"].value_counts().sort_index()
print("Con 20 semillas distintas, ¿qué grado gana K-Fold 5?")
for grado, veces in conteo.items():
    print(f"  grado {grado}: {veces} de 20 veces")

# --- Comprobación opcional: fuga de información -----------------
# INCORRECTO: escalar con TODOS los datos antes de la validación cruzada
# (la media y la desviación "ven" a los hogares de validación).
mejor5 = cfg.mejor_grado(pd.read_csv(cfg.RESULTADOS / "kfold5_por_grado.csv"))
cv = KFold(n_splits=5, shuffle=True, random_state=cfg.SEMILLA)
X_escalado_con_fuga = StandardScaler().fit_transform(X)
modelo_sin_escalar = cfg.crear_modelo(mejor5).set_params(escalar="passthrough")
mse_con_fuga = -cross_val_score(modelo_sin_escalar, X_escalado_con_fuga, y, cv=cv,
                                scoring="neg_mean_squared_error").mean()
# CORRECTO: el Pipeline escala dentro de cada pliegue
mse_sin_fuga = -cross_val_score(cfg.crear_modelo(mejor5), X, y, cv=cv,
                                scoring="neg_mean_squared_error").mean()
print(f"\nFuga de información (grado {mejor5}): con fuga {mse_con_fuga:.6f} | "
      f"con Pipeline {mse_sin_fuga:.6f} | diferencia {abs(mse_con_fuga - mse_sin_fuga):.2e}")
