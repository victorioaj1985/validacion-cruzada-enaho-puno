"""
config.py
---------
Configuración común a todos los scripts del proyecto:
rutas de carpetas, semilla aleatoria, colores de las gráficas
y la función que construye el modelo (Pipeline).

No necesitas ejecutar este archivo: los demás scripts lo importan.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# ---------------------------------------------------------------
# 1. Rutas (funcionan igual en Windows, Mac y Linux)
# ---------------------------------------------------------------
CARPETA_CODIGO = Path(__file__).resolve().parent
RAIZ = CARPETA_CODIGO.parent

DATOS_CRUDOS = RAIZ / "datos" / "crudos"
DATOS_PROCESADOS = RAIZ / "datos" / "procesados"
GRAFICAS = RAIZ / "graficas"
RESULTADOS = RAIZ / "resultados"

# Archivo nacional del INEI (opcional: solo si lo descargas tú)
ARCHIVO_NACIONAL = DATOS_CRUDOS / "Sumaria-2025.csv"
# Filas de Puno extraídas del archivo nacional (viene en el repositorio)
ARCHIVO_PUNO_CRUDO = DATOS_CRUDOS / "sumaria-2025-puno.csv"
# Base lista para el modelo (la crea 01_preparar_datos.py)
ARCHIVO_MODELO = DATOS_PROCESADOS / "puno_gasto_ingreso.csv"

for carpeta in (DATOS_PROCESADOS, GRAFICAS, RESULTADOS):
    carpeta.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------
# 2. Parámetros del análisis
# ---------------------------------------------------------------
SEMILLA = 42                 # para que los resultados se repitan igual
GRADOS = list(range(1, 11))  # polinomios de grado 1 a 10
CODIGO_PUNO = "21"           # los 2 primeros dígitos del UBIGEO de Puno

# Variables del modelo
X_COLUMNA = "log_ingreso_pc"   # ln(ingreso neto mensual por persona)
Y_COLUMNA = "log_gasto_pc"     # ln(gasto total mensual por persona)
GRUPO_COLUMNA = "CONGLOME"     # conglomerado (grupo de viviendas vecinas)

# ---------------------------------------------------------------
# 3. Colores y estilo (tomados de las diapositivas)
# ---------------------------------------------------------------
TEAL_OSCURO = "#006973"   # títulos, entrenamiento, ajuste adecuado
TEAL_MEDIO = "#408E96"    # bloques de entrenamiento en el esquema
NARANJA = "#E09628"       # validación, sobreajuste
NARANJA_CLARO = "#E5A648" # bloques de validación en el esquema
GRIS_PUNTOS = "#818181"   # puntos de los datos
GRIS_EJES = "#4D4D4D"

plt.rcParams.update({
    "font.family": "sans-serif",
    # Usa la primera fuente que exista en tu computadora
    "font.sans-serif": ["Fira Sans", "Segoe UI", "Arial", "DejaVu Sans"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": GRIS_EJES,
    "axes.labelcolor": GRIS_EJES,
    "xtick.color": GRIS_EJES,
    "ytick.color": GRIS_EJES,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 200,
})


def titulo_diapositiva(fig, texto):
    """Escribe el título arriba a la izquierda, en verde azulado y con una
    rayita debajo, como en las diapositivas."""
    fig.text(0.035, 0.93, texto, fontsize=20, fontweight="bold",
             color=TEAL_OSCURO, ha="left", va="center")
    fig.add_artist(plt.Line2D([0.035, 0.115], [0.875, 0.875],
                              color=TEAL_OSCURO, linewidth=2.5))


def miles(n):
    """1000 -> '1 000' (espacio como separador de miles)."""
    return f"{n:,}".replace(",", " ")


def coma(valor, decimales=3):
    """0.272 -> '0,272' (coma decimal, como en las diapositivas)."""
    return f"{valor:.{decimales}f}".replace(".", ",")


def mostrar_o_cerrar(fig):
    """En Positron (o Jupyter) muestra la gráfica en el panel Plots.
    Si se ejecuta desde una terminal, solo la cierra (ya está guardada)."""
    if "ipykernel" in sys.modules:
        plt.show()
    else:
        plt.close(fig)


# ---------------------------------------------------------------
# 4. El modelo: un Pipeline (evita la fuga de información)
# ---------------------------------------------------------------
def crear_modelo(grado):
    """Devuelve un Pipeline con tres pasos:

    1. StandardScaler: resta la media y divide entre la desviación estándar.
       Dentro de la validación cruzada, la media y la desviación se calculan
       SOLO con los datos de entrenamiento de cada pliegue (sin fuga).
    2. PolynomialFeatures: crea x, x^2, ..., x^grado.
    3. LinearRegression: ajusta la recta/curva por mínimos cuadrados.
    """
    return Pipeline([
        ("escalar", StandardScaler()),
        ("polinomio", PolynomialFeatures(degree=grado, include_bias=False)),
        ("regresion", LinearRegression()),
    ])


# ---------------------------------------------------------------
# 5. Funciones de ayuda que usan varios scripts
# ---------------------------------------------------------------
def cargar_datos_modelo():
    """Lee la base preparada y devuelve X (matriz), y (vector),
    grupos (conglomerados) y la tabla completa."""
    import pandas as pd

    if not ARCHIVO_MODELO.exists():
        raise FileNotFoundError(
            f"No encuentro {ARCHIVO_MODELO}. Ejecuta primero 01_preparar_datos.py"
        )
    tabla = pd.read_csv(ARCHIVO_MODELO, dtype={"CONGLOME": str, "UBIGEO": str})
    X = tabla[[X_COLUMNA]].to_numpy()
    y = tabla[Y_COLUMNA].to_numpy()
    grupos = tabla[GRUPO_COLUMNA].to_numpy()
    return X, y, grupos, tabla


def evaluar_por_grado(cv, X, y, grupos=None):
    """Para cada grado (1 a 10) hace validación cruzada con el esquema `cv`
    y devuelve dos tablas:
      - resumen: error medio de entrenamiento y de validación por grado
      - por_pliegue: el error de validación de cada pliegue (para el esquema)
    El error es el MSE (error cuadrático medio)."""
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import cross_validate

    filas, pliegues = [], []
    for grado in GRADOS:
        r = cross_validate(
            crear_modelo(grado), X, y, cv=cv, groups=grupos,
            scoring="neg_mean_squared_error", return_train_score=True,
        )
        mse_val = -r["test_score"]      # sklearn devuelve el MSE con signo menos
        mse_ent = -r["train_score"]
        k = len(mse_val)
        filas.append({
            "grado": grado,
            "mse_entrenamiento": mse_ent.mean(),
            "mse_validacion": mse_val.mean(),
            "de_validacion": mse_val.std(ddof=1),
            "ee_validacion": mse_val.std(ddof=1) / np.sqrt(k),
            "n_ajustes": k,
        })
        for i, valor in enumerate(mse_val, start=1):
            pliegues.append({"grado": grado, "pliegue": i, "mse_validacion": valor})
    return pd.DataFrame(filas), pd.DataFrame(pliegues)


def mejor_grado(resumen):
    """Grado con el menor error de validación."""
    return int(resumen.loc[resumen["mse_validacion"].idxmin(), "grado"])


def grado_un_error_estandar(resumen):
    """Regla de 'un error estándar': el grado más simple cuyo error de
    validación no supera (mínimo + 1 error estándar del mínimo)."""
    fila_min = resumen.loc[resumen["mse_validacion"].idxmin()]
    limite = fila_min["mse_validacion"] + fila_min["ee_validacion"]
    candidatos = resumen[resumen["mse_validacion"] <= limite]
    return int(candidatos["grado"].min()), float(limite)
