# Validación cruzada con datos reales: ENAHO 2025, Puno

Ejemplo práctico del tema **Validación cruzada** (Ciencia de Datos I) hecho en
Python con datos reales del INEI.

**Pregunta:** si conozco el ingreso mensual por persona de un hogar de Puno,
¿qué tan bien puedo predecir cuánto gasta por persona? ¿Conviene una recta o una
curva más complicada (polinomio de grado 2, 3, …, 10)?

Para responder sin hacernos trampa, comparamos cinco formas de medir el error
con datos que el modelo **no vio**: partición 70/30, K-Fold 5, K-Fold 10,
GroupKFold (por conglomerado) y LOOCV (dejar uno fuera).

---

## Datos

- **Fuente:** INEI, ENAHO 2025 (metodología actualizada, anual), módulo 34
  *Sumarias*. Portal: https://proyectos.inei.gob.pe/microdatos/
- **Filas:** 1 079 hogares de Puno (UBIGEO 21xxxx), en 185 conglomerados,
  70 distritos y 13 provincias.
- **Variables del modelo:**
  - X = ln(ingreso neto mensual por persona) = ln(INGHOG2D / (12 × MIEPERHO))
  - y = ln(gasto total mensual por persona) = ln(GASHOG2D / (12 × MIEPERHO))
  - grupo = CONGLOME (conglomerado)
- **Importante:** el archivo nacional **no se bajó del servidor del INEI**, sino de
  una copia pública en GitHub (`russbell456/Inteligencia-Artificial`). Se verificó
  contra una segunda copia y contra las cifras oficiales (pobreza 2025: Perú 25,7 %,
  Puno 37,5 %; ambas se reproducen exactas). Detalles y pasos para bajarla tú mismo
  del INEI: [`datos/FUENTE_DATOS.md`](datos/FUENTE_DATOS.md).

## Estructura

```
validacion-cruzada-enaho-puno/
├── README.md
├── requirements.txt
├── codigo/
│   ├── config.py                       rutas, colores y el Pipeline
│   ├── 01_preparar_datos.py            limpieza y variables
│   ├── 02_explorar_datos.py            estadísticas y dispersión
│   ├── 03_particion_70_30.py           una sola partición
│   ├── 04_kfold_5_y_10.py              K-Fold 5 y 10
│   ├── 05_groupkfold.py                validación agrupada
│   ├── 06_elegir_k_y_loocv.py          k = 2 ... 50 y LOOCV (k = n)
│   ├── 07_comparar_y_modelo_final.py   tabla comparativa y modelo final
│   ├── 08_graficas.py                  gráficas principales (01 a 03)
│   ├── 09_graficas_adicionales.py      gráficas 04 a 12
│   └── ejecutar_todo.py                corre todo en orden
├── datos/
│   ├── FUENTE_DATOS.md
│   ├── crudos/sumaria-2025-puno.csv
│   └── procesados/puno_gasto_ingreso.csv
├── graficas/                           13 gráficas PNG
├── resultados/                         tablas CSV y resumen.txt
└── informe/                            artículo en LaTeX (main.tex) y PDF
```

## Cómo ejecutarlo en Positron (Windows)

1. Instala Python 3.11 o 3.12 desde https://www.python.org (marca *Add python.exe to PATH*).
2. Abre Positron → **File → Open Folder** → elige la carpeta `validacion-cruzada-enaho-puno`.
3. Abre una terminal (**Terminal → New Terminal**) y escribe:
   ```
   python -m pip install -r requirements.txt
   ```
4. Abre `codigo/ejecutar_todo.py` y pulsa el botón **▷ Run** (arriba a la derecha del editor).
5. Las gráficas aparecen en el panel *Plots* y se guardan en `graficas/`;
   las tablas quedan en `resultados/`. Todo tarda menos de un minuto
   (LOOCV hace 10 790 ajustes y es la parte más lenta).

También puedes correr los scripts uno por uno, en orden (01 → 09).

## Resultados

Error cuadrático medio (MSE) de validación, en logaritmos (más bajo = mejor):

| Grado | Entrenamiento (K-Fold 5) | 70/30 | K-Fold 5 | K-Fold 10 | GroupKFold 5 | LOOCV |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,2744 | 0,2457 | 0,2757 | 0,2758 | 0,2757 | 0,2757 |
| 2 | 0,2735 | 0,2439 | 0,2751 | 0,2751 | 0,2750 | 0,2755 |
| 3 | 0,2707 | 0,2437 | 0,2736 | 0,2738 | 0,2723 | 0,2739 |
| 4 | 0,2705 | 0,2449 | 0,2758 | 0,2752 | 0,2738 | 0,2756 |
| 5 | 0,2698 | 0,2455 | 0,2757 | 0,2760 | 0,2758 | 0,2767 |
| 6 | 0,2674 | **0,2358** | **0,2717** | **0,2724** | 0,2723 | 0,2730 |
| 7 | 0,2668 | 0,2721 | 0,2722 | 0,2729 | **0,2718** | **0,2721** |
| 8 | 0,2667 | 0,5327 | 0,2743 | 0,2750 | 0,2747 | 0,2735 |
| 9 | 0,2664 | 0,5706 | 0,2831 | 0,2842 | 0,2775 | 0,2796 |
| 10 | 0,2662 | 2,6497 | 0,2917 | 0,2909 | 0,2868 | 0,2937 |

| Método | Ajustes por grado | Mejor grado | Regla de 1 error estándar |
|---|---:|---:|---:|
| Partición 70/30 | 1 | 6 | — |
| K-Fold 5 | 5 | 6 | 1 |
| K-Fold 10 | 10 | 6 | 1 |
| GroupKFold 5 | 5 | 7 | 1 |
| LOOCV (k = n) | 1 079 | 7 | 1 |

**Elegir k** (error del grado 6, promedio de 10 semillas): k = 2 → 0,2757;
k = 3 → 0,2745; k = 5 → 0,2728; k = 10 → 0,2730; k = 20 → 0,2730;
k = 50 → 0,2730; LOOCV → 0,2730. Con k = 2 el error sale más alto y más variable;
desde k = 5 casi no cambia, pero el costo crece con k.

**Modelo final:** polinomio de grado 6 (el que elige K-Fold 5), reajustado con los
1 079 hogares. R² = 0,297. Error esperado en datos nuevos: MSE = 0,272.

### Gráficas

| Archivo | Qué muestra |
|---|---|
| `00_dispersion.png` | Nube de puntos gasto vs. ingreso |
| `01_complejidad_modelo.png` | Subajuste (grado 1), mejor grado (6) y sobreajuste (grado 10) |
| `02_esquema_5_pliegues.png` | Esquema de K-Fold 5 con los errores reales |
| `03_error_vs_grado.png` | Error de entrenamiento y de validación según el grado |
| `04_una_sola_particion.png` | Partición 70/30 y su error |
| `05_otra_particion_otro_error.png` | 5 particiones al azar, 5 errores distintos |
| `06_promedio_k_errores.png` | Los 5 errores de K-Fold 5 y su promedio |
| `07_elegir_k.png` | Error estimado y costo según k (incluye LOOCV) |
| `08_agrupada_groupkfold.png` | K-Fold normal vs. GroupKFold por conglomerado |
| `09_estabilidad_mejor_grado.png` | Qué grado gana con 20 semillas |
| `10_fuga_de_informacion.png` | Escalar antes de dividir vs. Pipeline |
| `11_flujo_completo.png` | Datos → K-Fold → elegir grado → reajustar |
| `12_comparacion_metodos.png` | Error por grado en los 5 métodos |

![Complejidad](graficas/01_complejidad_modelo.png)
![Pliegues](graficas/02_esquema_5_pliegues.png)
![Error vs grado](graficas/03_error_vs_grado.png)
![Comparación](graficas/12_comparacion_metodos.png)

## Interpretación en palabras sencillas

- **El mejor grado no fue 3, fue 6** (K-Fold 5 y 10) o 7 (GroupKFold y LOOCV). No se forzó.
- **Pero la diferencia es pequeñísima.** Entre el grado 1 (una recta) y el 6, el
  error baja solo de 0,276 a 0,272, mientras que de un pliegue a otro el error varía
  bastante más (desviación estándar ≈ 0,036). La *regla de un error estándar*
  (elegir el modelo más simple que no sea claramente peor) se queda con la **recta**.
- **El sobreajuste sí se ve claro:** el error de entrenamiento siempre baja al subir
  el grado, pero el de validación sube con los grados 9 y 10.
- **Una sola partición 70/30 engaña:** dio errores más bajos que la validación cruzada
  por pura suerte (el 30 % salió "fácil"). Con otras 5 semillas, el error del grado 6
  fue de 0,246 a 0,283 y el "mejor grado" cambió entre 2, 3 y 7. Además, el grado 10
  tuvo un error de 2,65 porque en el 30 % cayó un hogar con más ingreso (S/ 8 150 por
  persona) que cualquiera de entrenamiento (máximo S/ 5 249): fuera de los datos, el
  polinomio "se dispara".
- **K-Fold 5, K-Fold 10 y LOOCV dicen casi lo mismo;** K-Fold 10 cuesta el doble de
  ajustes y LOOCV, 1 079 por grado.
- **El grado ganador no es estable:** con 20 semillas de K-Fold 5 ganó el 7 (11 veces),
  el 6 (7 veces) y el 3 (2 veces).
- **GroupKFold dio errores parecidos:** separar por conglomerado no empeoró la
  predicción, porque el modelo solo usa el ingreso del propio hogar.
- **En soles:** el gasto real suele estar entre 0,59 y 1,68 veces el gasto predicho.
  Un hogar con S/ 1 000 por persona gasta típicamente unos S/ 660.
- **Elasticidad:** con la recta (grado 1), si el ingreso por persona sube 1 %, el gasto
  por persona sube cerca de 0,39 %.

## Limitaciones

1. Solo un predictor (el ingreso): explica cerca del 30 % de la variación del gasto.
2. Ingreso y gasto vienen de la misma encuesta y tienen error de medición; el 43 %
   de los hogares registra más gasto que ingreso.
3. Los polinomios altos se comportan mal en los extremos (muy pocos hogares con
   más de S/ 4 000 por persona: 15). Por ejemplo, el modelo de grado 6 predice menos
   gasto con S/ 4 000 que con S/ 2 000, lo cual no tiene sentido.
4. No se usan los factores de expansión: los resultados describen la muestra, no
   son estimaciones oficiales para toda la población de Puno.
5. Un año y un departamento: no se sabe si el modelo sirve para otros años o regiones.
6. Se eligió el grado y se midió el error con los mismos pliegues; para un error
   final sin sesgo haría falta validación anidada o un conjunto de prueba aparte.
7. La copia de los datos no se bajó directamente del INEI (ver `datos/FUENTE_DATOS.md`).

## Créditos

Datos: Instituto Nacional de Estadística e Informática (INEI), ENAHO 2025.
Código: Python (pandas, scikit-learn, matplotlib).
