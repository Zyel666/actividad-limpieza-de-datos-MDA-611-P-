# %% [markdown]
# # Challenge G-3: Detección de Transacciones Financieras Fraudulentas
# **Materia:** Minería de Datos
# **Autor:** Josias Quispe Yauripara
#
# **Objetivo:** entrenar y validar un modelo supervisado que identifique transacciones fraudulentas
# en el dataset *Credit Card Fraud Detection* (Dal Pozzolo et al., 2015): 284,807 transacciones en 48 horas,
# 31 atributos (`Time`, `Amount`, `V1`–`V28` de PCA y la etiqueta `Class`).
#
# ## Cumplimiento del reglamento
# | Regla | Cómo se cumple en este cuaderno |
# |---|---|
# | 1. Sin fuga de datos | El escalado (`RobustScaler`) va dentro de un `Pipeline`, así solo hace *fit* con datos de entrenamiento. El balanceo se hace con `class_weight` dentro del entrenamiento. La selección de variables y el umbral se calculan solo con el set de entrenamiento. |
# | 2. Partición estratificada | `train_test_split(..., stratify=y, random_state=42)` y `StratifiedKFold` en la validación cruzada. |
# | 3. Sin datos externos | Solo se usa `creditcard.csv`. Las variables nuevas (`Hora`, `Amount_log`) se derivan matemáticamente de `Time` y `Amount`. |
# | 5. Recall > 0 | Se verifica con un `assert` antes de guardar las predicciones. |
# | Tabla 1 | Se usa el 100% de las filas (284,807 > 50,000) y el 100% de los fraudes. Se seleccionan 8 variables con 3 métodos formales y se compara contra el conjunto completo. |
# | Métricas | Principal: **PR-AUC** (Average Precision). Secundaria: **F1 de la clase fraude**. No se usa Accuracy para decidir nada. |

# %% [markdown]
# ## 1. Librerías y configuración

# %%
import time
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.feature_selection import mutual_info_classif, RFE
from sklearn.metrics import (average_precision_score, f1_score, precision_score, recall_score,
                             precision_recall_curve, roc_auc_score, confusion_matrix,
                             classification_report, PrecisionRecallDisplay)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

SEMILLA = 42            # semilla reproducible (Regla 2)
TAM_TEST = 0.20         # 20% reservado para la evaluación final
N_FOLDS = 5             # folds de la validación cruzada
N_VARIABLES = 8         # tamaño del subconjunto reducido (entre 5 y 10, Tabla 1)

# Submuestreo opcional (Tabla 1): solo si la PC no tiene memoria suficiente.
# Si se activa, se conservan TODOS los fraudes y solo se reduce la clase mayoritaria.
USAR_SUBMUESTREO = False
FILAS_OBJETIVO = 100_000

CARPETA_DATOS = Path("data")
CARPETA_SALIDA = Path("outputs")
CARPETA_SALIDA.mkdir(exist_ok=True)
np.random.seed(SEMILLA)

# %% [markdown]
# ## 2. Carga de datos
# El cuaderno acepta `data/creditcard.csv` o directamente el zip `data/creditcard_csv.zip` (pandas lo descomprime solo).

# %%
def cargar_datos(carpeta: Path) -> pd.DataFrame:
    for nombre in ["creditcard.csv", "creditcard_csv.zip", "creditcard.zip"]:
        ruta = carpeta / nombre
        if ruta.exists():
            print(f"Leyendo {ruta} ...")
            return pd.read_csv(ruta)
    raise FileNotFoundError("Copia creditcard.csv o creditcard_csv.zip dentro de la carpeta 'data/'.")

df = cargar_datos(CARPETA_DATOS)
# En algunas versiones del archivo la clase viene como texto "'0'" / "'1'": se normaliza a entero.
df["Class"] = df["Class"].astype(str).str.replace("'", "", regex=False).astype(int)
print("Dimensiones:", df.shape)
df.head()

# %% [markdown]
# ## 3. Análisis exploratorio (EDA)

# %%
print("Valores nulos totales:", int(df.isnull().sum().sum()))
print("Filas duplicadas:", int(df.duplicated().sum()), "(se conservan: la Tabla 1 exige mantener el 100% de los fraudes)")
conteo = df["Class"].value_counts().sort_index()
print("\nDistribución de clases:")
print(pd.DataFrame({"casos": conteo, "porcentaje": (conteo / len(df) * 100).round(4)}))
df[["Time", "Amount"]].describe().T

# %%
fig, ejes = plt.subplots(1, 3, figsize=(17, 4.5))
conteo.plot(kind="bar", ax=ejes[0], color=["#4C72B0", "#C44E52"], logy=True)
ejes[0].set_title("Clases (escala logarítmica)")
ejes[0].set_xticklabels(["Legítima (0)", "Fraude (1)"], rotation=0)

sns.boxplot(data=df, x="Class", y="Amount", ax=ejes[1], showfliers=False, palette=["#4C72B0", "#C44E52"])
ejes[1].set_title("Monto por clase (sin atípicos)")

horas = (df["Time"] / 3600) % 24
ejes[2].hist(horas[df.Class == 0], bins=24, density=True, alpha=.6, label="Legítima")
ejes[2].hist(horas[df.Class == 1], bins=24, density=True, alpha=.6, label="Fraude", color="#C44E52")
ejes[2].set_title("Distribución por hora del día"); ejes[2].set_xlabel("Hora"); ejes[2].legend()
plt.tight_layout(); plt.savefig(CARPETA_SALIDA / "01_eda.png", dpi=120); plt.show()

# %% [markdown]
# **Observaciones:**
# - No hay valores nulos, por lo que no hace falta imputar.
# - Solo el **0.173%** de las transacciones son fraude (492 de 284,807). Un modelo que diga siempre "legítima"
#   tendría 99.83% de Accuracy y no serviría (Regla 5). Por eso se evalúa con PR-AUC y F1.
# - Los fraudes son más frecuentes, en proporción, durante la madrugada. Eso justifica crear la variable `Hora`.
# - `Amount` tiene mucha asimetría y valores atípicos, por eso se transforma con `log1p` y se usa `RobustScaler` (mediana e IQR).

# %% [markdown]
# ## 4. Ingeniería de características
# Son transformaciones **fila por fila**: no aprenden nada del conjunto de datos (no hay *fit*), así que aplicarlas
# antes de la partición **no** produce fuga de datos.
# - `Hora = (Time / 3600) mod 24` → hora aproximada del día.
# - `Amount_log = log(1 + Amount)` → reduce la asimetría del monto.

# %%
df["Hora"] = (df["Time"] / 3600) % 24
df["Amount_log"] = np.log1p(df["Amount"])

# Tabla 1: hasta 30 variables originales + derivadas de Time y Amount.
VARIABLES_COMPLETAS = [f"V{i}" for i in range(1, 29)] + ["Amount_log", "Hora"]
print(len(VARIABLES_COMPLETAS), "variables predictoras en el conjunto completo")

# %% [markdown]
# ### Submuestreo opcional (desactivado por defecto)
# Si `USAR_SUBMUESTREO = True`: se conservan los 492 fraudes y se toma una muestra aleatoria de legítimas hasta
# llegar a `FILAS_OBJETIVO` filas. Ese submuestreo solo reduce volumen por capacidad de cómputo, como permite la
# Tabla 1; el desbalance real se mantiene parecido.

# %%
if USAR_SUBMUESTREO:
    fraudes = df[df.Class == 1]
    legitimas = df[df.Class == 0].sample(n=FILAS_OBJETIVO - len(fraudes), random_state=SEMILLA)
    datos = pd.concat([fraudes, legitimas]).sample(frac=1, random_state=SEMILLA)
    print("Submuestreo activado:", datos.shape, "| fraudes conservados:", int(datos.Class.sum()))
else:
    datos = df
    print("Se usa el dataset completo:", datos.shape)

X = datos[VARIABLES_COMPLETAS]
y = datos["Class"]

# %% [markdown]
# ## 5. Partición estratificada entrenamiento / prueba (Regla 2)
# Se separa **antes** de cualquier escalado, selección de variables o balanceo (Regla 1).
# El conjunto de prueba queda reservado y solo se usa una vez, al final.

# %%
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TAM_TEST, stratify=y, random_state=SEMILLA)

resumen_particion = pd.DataFrame({
    "filas": [len(y_train), len(y_test)],
    "fraudes": [int(y_train.sum()), int(y_test.sum())],
    "% fraude": [round(y_train.mean() * 100, 4), round(y_test.mean() * 100, 4)],
}, index=["Entrenamiento", "Prueba"])
resumen_particion

# %% [markdown]
# ## 6. Selección de variables (solo con datos de entrenamiento)
# Se usan tres métodos formales, como pide la Tabla 1:
# 1. **Información mutua** (estadístico): mide cuánta información aporta cada variable sobre `Class`, incluso si la relación no es lineal.
# 2. **Importancia de Random Forest** (algorítmico): reducción media de impureza de Gini.
# 3. **Eliminación recursiva de características (RFE)** con regresión logística: elimina una variable a la vez, la menos útil.
#
# Cada método genera un *ranking*. Se promedian los rankings (consenso) y se eligen las 8 mejores.
# Además se revisa la correlación entre las elegidas para evitar redundancia.

# %%
inicio = time.time()

# 6.1 Información mutua (en una muestra estratificada del train para acelerar; incluye TODOS los fraudes del train)
idx_fraude = y_train[y_train == 1].index
idx_legit = y_train[y_train == 0].sample(n=min(60_000, int((y_train == 0).sum())), random_state=SEMILLA).index
idx_mi = idx_fraude.union(idx_legit)
mi = mutual_info_classif(X_train.loc[idx_mi], y_train.loc[idx_mi], random_state=SEMILLA)
s_mi = pd.Series(mi, index=VARIABLES_COMPLETAS)

# 6.2 Importancia de Random Forest
rf_sel = RandomForestClassifier(n_estimators=150, min_samples_leaf=5, class_weight="balanced_subsample",
                                n_jobs=-1, random_state=SEMILLA)
rf_sel.fit(X_train, y_train)
s_rf = pd.Series(rf_sel.feature_importances_, index=VARIABLES_COMPLETAS)

# 6.3 RFE con regresión logística (el escalado se ajusta solo con el train)
X_train_esc = RobustScaler().fit_transform(X_train)
rfe = RFE(LogisticRegression(max_iter=2000, class_weight="balanced"), n_features_to_select=1, step=1)
rfe.fit(X_train_esc, y_train)
s_rfe = pd.Series(rfe.ranking_, index=VARIABLES_COMPLETAS)   # 1 = la más importante

ranking = pd.DataFrame({
    "info_mutua": s_mi.round(5),
    "importancia_RF": s_rf.round(5),
    "rank_MI": s_mi.rank(ascending=False).astype(int),
    "rank_RF": s_rf.rank(ascending=False).astype(int),
    "rank_RFE": s_rfe.astype(int),
})
ranking["rank_promedio"] = ranking[["rank_MI", "rank_RF", "rank_RFE"]].mean(axis=1).round(2)
ranking = ranking.sort_values("rank_promedio")
VARIABLES_SELECCIONADAS = ranking.index[:N_VARIABLES].tolist()
ranking.to_csv(CARPETA_SALIDA / "ranking_variables.csv")

print(f"Tiempo: {time.time() - inicio:.1f} s")
print("Variables seleccionadas:", VARIABLES_SELECCIONADAS)
ranking.head(12)

# %%
fig, ejes = plt.subplots(1, 2, figsize=(16, 5.5))
top = ranking.head(15)
colores = ["#C44E52" if v in VARIABLES_SELECCIONADAS else "#9AA5B1" for v in top.index]
ejes[0].barh(top.index[::-1], top["rank_promedio"][::-1], color=colores[::-1])
ejes[0].set_title("Ranking promedio (MI + RF + RFE) — menor es mejor\nrojo = seleccionadas")
corr = X_train[VARIABLES_SELECCIONADAS].assign(Class=y_train).corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ejes[1])
ejes[1].set_title("Correlación (train) de las variables seleccionadas y Class")
plt.tight_layout(); plt.savefig(CARPETA_SALIDA / "02_seleccion_variables.png", dpi=120); plt.show()

max_corr = corr.drop("Class").drop(columns="Class").abs().where(~np.eye(N_VARIABLES, dtype=bool)).max().max()
print(f"Máxima correlación absoluta entre variables seleccionadas: {max_corr:.2f}")

# %% [markdown]
# **Interpretación:** las variables elegidas aparecen arriba en los tres métodos a la vez, así que la selección no
# depende de un solo criterio. Como `V1`–`V28` vienen de un PCA, casi no están correlacionadas entre sí; por eso
# las 8 elegidas aportan información distinta y no redundante.

# %% [markdown]
# ## 7. Modelos candidatos y validación cruzada estratificada
# Se comparan 3 algoritmos × 2 espacios de variables (8 seleccionadas vs. 30 completas) con
# `StratifiedKFold` de 5 folds **solo dentro del train**.
#
# - **Regresión logística**: modelo base, lineal e interpretable. Lleva `RobustScaler` dentro del Pipeline.
# - **Random Forest**: captura relaciones no lineales y es robusto a atípicos.
# - **HistGradientBoosting**: boosting de árboles, en la línea de XGBoost o LightGBM, incluido en scikit-learn.
#
# **Desbalance:** se usa `class_weight` (penaliza más los errores en fraude) en lugar de SMOTE. Los pesos solo
# actúan cuando el modelo se entrena con cada fold, así que no se generan datos sintéticos y no hay fuga.
#
# Con `cross_val_predict` se obtienen probabilidades *out-of-fold*: cada fila del train recibe una predicción de un
# modelo que no la vio. Con ellas se calcula el PR-AUC de validación y, más adelante, el umbral óptimo.

# %%
def crear_modelos():
    return {
        "Regresion_Logistica": Pipeline([
            ("escalado", RobustScaler()),
            ("modelo", LogisticRegression(max_iter=2000, class_weight="balanced", C=0.1)),
        ]),
        "Random_Forest": Pipeline([
            ("escalado", RobustScaler()),   # no es necesario en árboles, pero se deja por uniformidad
            ("modelo", RandomForestClassifier(n_estimators=200, min_samples_leaf=3, max_features="sqrt",
                                              class_weight="balanced_subsample", n_jobs=-1,
                                              random_state=SEMILLA)),
        ]),
        "HistGradientBoosting": Pipeline([
            ("escalado", RobustScaler()),
            ("modelo", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=31,
                                                      l2_regularization=1.0, class_weight={0: 1, 1: 10},
                                                      random_state=SEMILLA)),
        ]),
    }

def mejor_umbral_f1(y_real, prob):
    """Devuelve el umbral que maximiza F1 en la curva Precisión-Sensibilidad."""
    prec, rec, umbrales = precision_recall_curve(y_real, prob)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    i = int(np.nanargmax(f1))
    return float(umbrales[i]), float(f1[i])

cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEMILLA)
espacios = {"8_seleccionadas": VARIABLES_SELECCIONADAS, "30_completas": VARIABLES_COMPLETAS}

resultados, probs_oof = [], {}
for nombre_esp, columnas in espacios.items():
    for nombre_mod, modelo in crear_modelos().items():
        t0 = time.time()
        prob = cross_val_predict(modelo, X_train[columnas], y_train, cv=cv,
                                 method="predict_proba", n_jobs=1)[:, 1]
        umbral, f1_opt = mejor_umbral_f1(y_train, prob)
        probs_oof[(nombre_mod, nombre_esp)] = prob
        resultados.append({
            "modelo": nombre_mod, "variables": nombre_esp,
            "PR_AUC_cv": average_precision_score(y_train, prob),
            "F1_umbral_0.5": f1_score(y_train, prob >= 0.5),
            "F1_umbral_optimo": f1_opt, "umbral_optimo": umbral,
            "ROC_AUC_cv": roc_auc_score(y_train, prob),
            "segundos": round(time.time() - t0, 1),
        })
        print(f"{nombre_mod:22s} | {nombre_esp:16s} | PR-AUC={resultados[-1]['PR_AUC_cv']:.4f} "
              f"| F1*={f1_opt:.4f} | {resultados[-1]['segundos']} s")

tabla_cv = pd.DataFrame(resultados).sort_values("PR_AUC_cv", ascending=False).reset_index(drop=True)
tabla_cv.to_csv(CARPETA_SALIDA / "comparacion_modelos_cv.csv", index=False)
tabla_cv.round(4)

# %%
fig, ax = plt.subplots(figsize=(10, 5))
piv = tabla_cv.pivot(index="modelo", columns="variables", values="PR_AUC_cv")
piv.plot(kind="bar", ax=ax, color=["#4C72B0", "#C44E52"])
ax.set_ylabel("PR-AUC (validación cruzada 5 folds)"); ax.set_ylim(0, 1)
ax.set_title("Comparación de modelos: 8 variables seleccionadas vs. 30 completas")
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
for c in ax.containers: ax.bar_label(c, fmt="%.3f")
plt.tight_layout(); plt.savefig(CARPETA_SALIDA / "03_comparacion_modelos.png", dpi=120); plt.show()

# %% [markdown]
# ## 8. Elección del modelo final y del umbral de decisión
# - **Modelo:** el de mayor PR-AUC en validación cruzada, la métrica principal del reglamento.
# - **Umbral:** el que maximiza F1 sobre las probabilidades *out-of-fold* del train. **No** se elige mirando el
#   conjunto de prueba, para no contaminar la evaluación final.

# %%
mejor = tabla_cv.iloc[0]
MODELO_FINAL, ESPACIO_FINAL = mejor["modelo"], mejor["variables"]
COLUMNAS_FINALES = espacios[ESPACIO_FINAL]
UMBRAL = float(mejor["umbral_optimo"])
print(f"Modelo final: {MODELO_FINAL} con {ESPACIO_FINAL} -> {COLUMNAS_FINALES}")
print(f"PR-AUC en CV: {mejor['PR_AUC_cv']:.4f} | umbral elegido (máx F1 en CV): {UMBRAL:.4f}")

# Mejor modelo usando solo el subconjunto reducido (para comparar en la prueba)
mejor_red = tabla_cv[tabla_cv.variables == "8_seleccionadas"].iloc[0]
print(f"Mejor con 8 variables: {mejor_red['modelo']} (PR-AUC CV {mejor_red['PR_AUC_cv']:.4f})")

# %% [markdown]
# ## 9. Entrenamiento final y evaluación en el conjunto de prueba reservado
# El modelo se reentrena con **todo** el train y se evalúa **una sola vez** en el test.

# %%
def evaluar(nombre_mod, nombre_esp, umbral):
    cols = espacios[nombre_esp]
    modelo = crear_modelos()[nombre_mod].fit(X_train[cols], y_train)
    prob = modelo.predict_proba(X_test[cols])[:, 1]
    pred = (prob >= umbral).astype(int)
    metricas = {
        "modelo": nombre_mod, "variables": nombre_esp, "umbral": round(umbral, 4),
        "PR_AUC": average_precision_score(y_test, prob),
        "F1_fraude": f1_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred),
        "ROC_AUC": roc_auc_score(y_test, prob),
    }
    return modelo, prob, pred, metricas

modelo_final, prob_test, pred_test, met_final = evaluar(MODELO_FINAL, ESPACIO_FINAL, UMBRAL)
comparacion_test = [met_final]
if (mejor_red["modelo"], mejor_red["variables"]) != (MODELO_FINAL, ESPACIO_FINAL):
    _, prob_red, _, met_red = evaluar(mejor_red["modelo"], "8_seleccionadas", float(mejor_red["umbral_optimo"]))
    comparacion_test.append(met_red)
else:
    prob_red = prob_test

tabla_test = pd.DataFrame(comparacion_test)
tabla_test.to_csv(CARPETA_SALIDA / "metricas_test.csv", index=False)
tabla_test.round(4)

# %%
print(classification_report(y_test, pred_test, target_names=["Legítima", "Fraude"], digits=4))

fig, ejes = plt.subplots(1, 2, figsize=(14, 5))
cm = confusion_matrix(y_test, pred_test)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ejes[0],
            xticklabels=["Legítima", "Fraude"], yticklabels=["Legítima", "Fraude"])
ejes[0].set_xlabel("Predicción"); ejes[0].set_ylabel("Real")
ejes[0].set_title(f"Matriz de confusión (test) — umbral {UMBRAL:.3f}")

PrecisionRecallDisplay.from_predictions(y_test, prob_test, ax=ejes[1],
                                        name=f"{MODELO_FINAL} ({ESPACIO_FINAL})")
if len(comparacion_test) > 1:
    PrecisionRecallDisplay.from_predictions(y_test, prob_red, ax=ejes[1],
                                            name=f"{mejor_red['modelo']} (8_seleccionadas)")
ejes[1].axhline(y_test.mean(), ls="--", color="gray", label=f"Azar (prevalencia {y_test.mean():.4f})")
ejes[1].set_title("Curva Precisión-Sensibilidad (test)"); ejes[1].legend(loc="lower left")
plt.tight_layout(); plt.savefig(CARPETA_SALIDA / "04_evaluacion_test.png", dpi=120); plt.show()

# %% [markdown]
# ## 10. Verificación de la Regla 5 e impacto operativo

# %%
tn, fp, fn, tp = cm.ravel()
assert recall_score(y_test, pred_test) > 0, "Recall = 0: el modelo sería descalificado (Regla 5)"
print(f"✔ Regla 5 cumplida: el modelo detecta {tp} de {tp + fn} fraudes (Recall = {tp / (tp + fn):.2%}).")

montos = datos.loc[X_test.index, "Amount"]
monto_fraude = montos[y_test == 1].sum()
monto_detectado = montos[(y_test == 1) & (pred_test == 1)].sum()
print(f"\nMonto total defraudado en el test : {monto_fraude:,.2f}")
print(f"Monto en fraudes detectados        : {monto_detectado:,.2f} ({monto_detectado / monto_fraude:.1%})")
print(f"Falsas alarmas                     : {fp} de {tn + fp:,} transacciones legítimas "
      f"({fp / (tn + fp):.4%}) → clientes que recibirían una verificación innecesaria")
print(f"Fraudes no detectados              : {fn}")

# %% [markdown]
# ### Importancia de variables del modelo final (interpretación)

# %%
from sklearn.inspection import permutation_importance
# Se calcula en una muestra del train (con todos sus fraudes), nunca en el test, por la Regla 1.
idx_perm = idx_fraude.union(y_train[y_train == 0].sample(n=20_000, random_state=SEMILLA).index)
perm = permutation_importance(modelo_final, X_train.loc[idx_perm, COLUMNAS_FINALES], y_train.loc[idx_perm],
                              scoring="average_precision", n_repeats=5, random_state=SEMILLA, n_jobs=1)
imp = pd.Series(perm.importances_mean, index=COLUMNAS_FINALES).sort_values()
imp.tail(15).plot(kind="barh", figsize=(8, 5), color="#C44E52",
                  title="Importancia por permutación (caída de PR-AUC)")
plt.tight_layout(); plt.savefig(CARPETA_SALIDA / "05_importancia_final.png", dpi=120); plt.show()

# %% [markdown]
# ## 11. Archivo de predicciones sobre el conjunto de evaluación (entregable b)
# Columnas:
# - `id_transaccion`: índice original de la fila en `creditcard.csv`.
# - `Class_real`: etiqueta verdadera.
# - `probabilidad_fraude`: salida del modelo.
# - `prediccion`: 1 si la probabilidad ≥ umbral.

# %%
predicciones = pd.DataFrame({
    "id_transaccion": X_test.index,
    "Class_real": y_test.values,
    "probabilidad_fraude": prob_test.round(6),
    "prediccion": pred_test,
})
predicciones.to_csv(CARPETA_SALIDA / "predicciones_test.csv", index=False)
joblib.dump({"modelo": modelo_final, "columnas": COLUMNAS_FINALES, "umbral": UMBRAL},
            CARPETA_SALIDA / "modelo_final.joblib")
print("Guardado: outputs/predicciones_test.csv y outputs/modelo_final.joblib")
print(predicciones["prediccion"].value_counts())
predicciones.head()

# %% [markdown]
# ## 12. Conclusiones
# 1. Por el desbalance extremo (0.17% de fraude), Accuracy no sirve para evaluar; con PR-AUC y F1 se ve el
#    desempeño real sobre la clase fraude.
# 2. El flujo no tiene fuga de datos: partición estratificada primero; escalado, pesos de clase, selección de
#    variables y umbral ajustados solo con el train; prueba usada una sola vez.
# 3. Las 8 variables seleccionadas por consenso de tres métodos (MI, RF, RFE) logran un desempeño cercano al
#    del conjunto completo de 30. El modelo queda más simple y rápido casi sin perder capacidad.
# 4. El umbral elegido equilibra fraudes detectados y falsas alarmas. Si el banco prioriza detectar más fraudes,
#    se puede bajar el umbral a cambio de más falsas alarmas; la curva PR muestra ese trade-off.
#
# **Referencias**
# - Dal Pozzolo, A., Caelen, O., Johnson, R. A., & Bontempi, G. (2015). *Calibrating Probability with Undersampling for Unbalanced Classification*. IEEE SSCI.
# - Saito, T., & Rehmsmeier, M. (2015). *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets*. PLoS ONE, 10(3).
