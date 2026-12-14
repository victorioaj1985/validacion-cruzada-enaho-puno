"""
07_comparar_y_modelo_final.py
-----------------------------
Paso 7: comparar los métodos y ajustar el modelo final.

Qué hace:
  - Junta en una tabla el mejor grado y el error de: 70/30, K-Fold 5,
    K-Fold 10, GroupKFold 5 y LOOCV (k = n).
  - Ajusta el modelo final con el grado elegido por K-Fold 5 usando TODOS
    los hogares (paso 4 del "flujo completo" de las diapositivas).
  - Traduce el modelo a soles con algunos ejemplos.
  - Guarda un resumen en resultados/resumen.txt
"""

import sys
from pathlib import Path

try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
except NameError:
    sys.path.insert(0, str(Path.cwd() / "codigo"))

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score

import config as cfg

X, y, grupos, tabla = cfg.cargar_datos_modelo()

# --- 1. Tabla comparativa ---------------------------------------
archivos = {
    "Partición 70/30": "particion_70_30_por_grado.csv",
    "K-Fold 5": "kfold5_por_grado.csv",
    "K-Fold 10": "kfold10_por_grado.csv",
    "GroupKFold 5 (conglomerados)": "groupkfold5_por_grado.csv",
    "LOOCV (k = n)": "loocv_por_grado.csv",
}
filas, tablas = [], {}
for metodo, archivo in archivos.items():
    ruta = cfg.RESULTADOS / archivo
    if not ruta.exists():
        raise FileNotFoundError(f"Falta {archivo}: ejecuta antes los scripts 03 a 06")
    res = pd.read_csv(ruta)
    tablas[metodo] = res
    g = cfg.mejor_grado(res)
    fila = {
        "metodo": metodo,
        "ajustes_por_grado": int(res["n_ajustes"].iloc[0]) if "n_ajustes" in res else 1,
        "mejor_grado": g,
        "mse_mejor_grado": res.loc[res["grado"] == g, "mse_validacion"].item(),
        "mse_grado_1": res.loc[res["grado"] == 1, "mse_validacion"].item(),
        "mse_grado_3": res.loc[res["grado"] == 3, "mse_validacion"].item(),
        "mse_grado_10": res.loc[res["grado"] == 10, "mse_validacion"].item(),
    }
    if "ee_validacion" in res:
        fila["grado_regla_1EE"] = cfg.grado_un_error_estandar(res)[0]
        fila["de_entre_pliegues_mejor"] = res.loc[res["grado"] == g, "de_validacion"].item()
    filas.append(fila)
comparacion = pd.DataFrame(filas)
comparacion.to_csv(cfg.RESULTADOS / "comparacion_metodos.csv", index=False)
print(comparacion.round(4).to_string(index=False))

# Tabla ancha: error de validación de cada método por grado
ancha = pd.DataFrame({"grado": cfg.GRADOS})
ancha["mse_entrenamiento_kfold5"] = tablas["K-Fold 5"]["mse_entrenamiento"].values
for metodo, res in tablas.items():
    ancha[metodo] = res["mse_validacion"].values
ancha.to_csv(cfg.RESULTADOS / "errores_validacion_por_metodo.csv", index=False)

# --- 2. Modelo final --------------------------------------------
grado_final = int(comparacion.loc[comparacion["metodo"] == "K-Fold 5", "mejor_grado"].item())
modelo_final = cfg.crear_modelo(grado_final).fit(X, y)   # con TODOS los hogares
pred = modelo_final.predict(X)
mse_final = mean_squared_error(y, pred)
r2_final = r2_score(y, pred)
mse_cv_final = tablas["K-Fold 5"].loc[tablas["K-Fold 5"]["grado"] == grado_final,
                                       "mse_validacion"].item()
rmse_cv = np.sqrt(mse_cv_final)

# Pendiente del modelo lineal (grado 1) en logaritmos = elasticidad gasto-ingreso:
# si el ingreso sube 1 %, el gasto sube aproximadamente "pendiente" %.
from sklearn.linear_model import LinearRegression
elasticidad = LinearRegression().fit(X, y).coef_[0]

# Ejemplos en soles: el modelo predice ln(gasto); exp() lo devuelve a soles.
# exp(predicción) es un valor "típico" (mediana), no el promedio exacto.
ejemplos = pd.DataFrame({"ingreso_mensual_por_persona": [200, 500, 1000, 2000, 4000]})
ejemplos["gasto_tipico_predicho"] = np.exp(
    modelo_final.predict(np.log(ejemplos[["ingreso_mensual_por_persona"]].to_numpy())))
ejemplos["gasto_como_%_del_ingreso"] = (100 * ejemplos["gasto_tipico_predicho"]
                                        / ejemplos["ingreso_mensual_por_persona"])
ejemplos = ejemplos.round(1)
ejemplos.to_csv(cfg.RESULTADOS / "ejemplos_prediccion_soles.csv", index=False)

print(f"\nModelo final: polinomio de grado {grado_final}, ajustado con {len(y):,} hogares")
print(f"  R² dentro de la muestra: {r2_final:.3f}")
print(f"  Error esperado en datos nuevos (MSE de K-Fold 5): {mse_cv_final:.4f} "
      f"-> raíz = {rmse_cv:.3f} en logaritmos")
print(f"  En palabras: el gasto real suele estar entre {np.exp(-rmse_cv):.2f} y "
      f"{np.exp(rmse_cv):.2f} veces el gasto predicho.")
print(f"  Modelo lineal (grado 1): elasticidad gasto-ingreso = {elasticidad:.3f} "
      f"(si el ingreso sube 1 %, el gasto sube cerca de {elasticidad:.2f} %)")
print("\nEjemplos (S/ al mes por persona):")
print(ejemplos.to_string(index=False))

# --- 3. Resumen en texto ----------------------------------------
estab = pd.read_csv(cfg.RESULTADOS / "kfold5_estabilidad_semillas.csv")
conteo = estab["mejor_grado"].value_counts().sort_index()
lineas = [
    "RESUMEN - Validación cruzada con la ENAHO 2025 (Puno)",
    "=" * 55,
    f"Hogares: {len(y):,}  |  Conglomerados: {len(np.unique(grupos))}",
    "Modelo: ln(gasto mensual por persona) = polinomio de ln(ingreso mensual por persona)",
    "",
    "Mejor grado según cada método:",
]
for _, f in comparacion.iterrows():
    texto = (f"  - {f['metodo']}: grado {int(f['mejor_grado'])}, "
             f"MSE = {f['mse_mejor_grado']:.4f}")
    if pd.notna(f.get("grado_regla_1EE")):
        texto += f"  (regla de 1 error estándar: grado {int(f['grado_regla_1EE'])})"
    lineas.append(texto)
lineas += [
    "",
    "Estabilidad (K-Fold 5 con 20 semillas): "
    + ", ".join(f"grado {g}: {v} veces" for g, v in conteo.items()),
    "",
    f"Modelo final: grado {grado_final}, R² = {r2_final:.3f}, "
    f"MSE de validación cruzada = {mse_cv_final:.4f}",
    f"Elasticidad gasto-ingreso (modelo lineal): {elasticidad:.3f}",
]
(cfg.RESULTADOS / "resumen.txt").write_text("\n".join(lineas), encoding="utf-8")
print(f"\nResumen guardado en: resultados/resumen.txt")
