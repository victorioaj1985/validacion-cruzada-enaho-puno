"""
05_groupkfold.py
----------------
Paso 5: validación cruzada AGRUPADA (GroupKFold).

¿Por qué? La ENAHO no elige hogares sueltos: elige CONGLOMERADOS (grupos de
viviendas vecinas) y encuesta varios hogares en cada uno. Los vecinos se
parecen entre sí. Si un hogar está en validación y su vecino en
entrenamiento, el modelo "ya conoce" algo de ese barrio y el error puede
salir demasiado optimista.

GroupKFold pone TODO el conglomerado en el mismo pliegue: o entrena o valida.
"""

import sys
from pathlib import Path

try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
except NameError:
    sys.path.insert(0, str(Path.cwd() / "codigo"))

import numpy as np
from sklearn.model_selection import GroupKFold, KFold

import config as cfg

X, y, grupos, tabla = cfg.cargar_datos_modelo()
print(f"{len(y):,} hogares en {len(np.unique(grupos))} conglomerados\n")

cv_grupos = GroupKFold(n_splits=5)

# Comprobación: ¿algún conglomerado aparece en entrenamiento y validación a la vez?
cv_normal = KFold(n_splits=5, shuffle=True, random_state=cfg.SEMILLA)
for nombre, cv in [("K-Fold 5 normal", cv_normal), ("GroupKFold 5", cv_grupos)]:
    compartidos = []
    divisiones = cv.split(X, y, groups=grupos) if nombre.startswith("Group") else cv.split(X, y)
    for idx_ent, idx_val in divisiones:
        compartidos.append(len(set(grupos[idx_ent]) & set(grupos[idx_val])))
    print(f"{nombre}: conglomerados que están a la vez en entrenamiento y "
          f"validación, por pliegue = {compartidos}")

resumen, por_pliegue = cfg.evaluar_por_grado(cv_grupos, X, y, grupos=grupos)
resumen.to_csv(cfg.RESULTADOS / "groupkfold5_por_grado.csv", index=False)
por_pliegue.to_csv(cfg.RESULTADOS / "groupkfold5_errores_por_pliegue.csv", index=False)

print("\n===== GroupKFold con k = 5 (grupos = conglomerados) =====")
print(resumen[["grado", "mse_entrenamiento", "mse_validacion", "de_validacion"]]
      .round(4).to_string(index=False))
mejor = cfg.mejor_grado(resumen)
simple, limite = cfg.grado_un_error_estandar(resumen)
print(f"Mejor grado: {mejor}   |   Regla de 1 error estándar: grado {simple}")
