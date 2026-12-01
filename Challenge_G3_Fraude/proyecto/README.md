# Challenge G-3: Detección de Transacciones Fraudulentas

Autor: Josias Quispe Yauripara · Materia: Minería de Datos

## Estructura
```
Challenge_G3_Deteccion_Fraude.ipynb   <- cuaderno principal (entregable a)
challenge_g3_script.py                <- mismo código en formato script (celdas "# %%")
requirements.txt
data/                                 <- aquí va creditcard_csv.zip o creditcard.csv
outputs/                              <- resultados (se regeneran al ejecutar)
   predicciones_test.csv              <- entregable b: predicciones del conjunto de prueba
   metricas_test.csv, comparacion_modelos_cv.csv, ranking_variables.csv
   modelo_final.joblib, figuras 01–05 .png
```

## Cómo ejecutar en Visual Studio Code
1. Instala Python 3.10 o superior y, en VS Code, las extensiones **Python** y **Jupyter**.
2. Abre esta carpeta en VS Code (Archivo → Abrir carpeta).
3. Copia `creditcard_csv.zip` dentro de `data/`.
4. En la terminal de VS Code:
   ```
   python -m venv .venv
   .venv\Scripts\activate          (Windows)   |   source .venv/bin/activate   (Linux/Mac)
   pip install -r requirements.txt
   ```
5. Abre `Challenge_G3_Deteccion_Fraude.ipynb`, elige el kernel `.venv` arriba a la derecha y pulsa **Run All**.

Tiempo aproximado: 10–15 min (Random Forest con validación cruzada es lo más lento).
Si la PC tiene poca RAM, pon `USAR_SUBMUESTREO = True` en la celda de configuración: se conservan
todos los fraudes y se reduce a 100,000 filas.

## Resultados obtenidos (semilla 42)
| Modelo | Variables | PR-AUC test | F1 fraude | Precisión | Recall |
|---|---|---|---|---|---|
| Random Forest | 30 completas | 0.865 | 0.837 | 0.837 | 0.837 |
| Random Forest | 8 seleccionadas | 0.856 | 0.832 | 0.859 | 0.806 |

Variables seleccionadas (consenso de Información Mutua + Importancia RF + RFE):
V14, V4, V10, V12, V17, V11, V16, V2.
