# Clasificación Multiclase de Intrusiones de Red con Deep Learning (UNSW-NB15)

Proyecto final de la materia de **Deep Learning** enfocado en la detección y clasificación multiclase de tráfico de red normal y 9 categorías de ciberataques mediante arquitecturas neuronales para datos tabulares bajo un escenario de desbalance severo de clases.

---

## Tabla de contenidos
1. [Descripción del problema y dataset](#descripción-del-problema-y-dataset)
2. [Preprocesamiento y manejo del desbalance](#preprocesamiento-y-manejo-del-desbalance)
3. [Arquitecturas evaluadas](#arquitecturas-evaluadas)
4. [Resultados en el conjunto de prueba](#resultados-en-el-conjunto-de-prueba)
5. [Principales hallazgos](#principales-hallazgos)
6. [Estructura del repositorio](#estructura-del-repositorio)
7. [Cómo reproducir el proyecto](#cómo-reproducir-el-proyecto)
8. [Autor y referencias](#autor-y-referencias)

---

## Descripción del problema y dataset

El objetivo es clasificar flujos de tráfico de red en **10 categorías** (`Normal` + 9 tipos de ataque) a partir del conjunto de datos **UNSW-NB15**.

* **Fuente:** [UNSW-NB15 en Kaggle (`mrwellsdavid/unsw-nb15`)](https://www.kaggle.com/datasets/mrwellsdavid/unsw-nb15) — archivo `UNSW_NB15_testing-set.csv`.
* **Dimensiones originales:** `175,341` registros y `45` columnas.
* **Desbalance de clases:** Desde `56,000` registros en `Normal` y `40,000` en `Generic`, hasta clases minoritarias críticas como `Analysis` (`2,000`), `Backdoor` (`1,746`), `Shellcode` (`1,133`) y `Worms` (`130`).

---

## Preprocesamiento y manejo del desbalance

Para evitar fuga de datos (*data leakage*) y asegurar una evaluación justa entre arquitecturas, se aplicó el siguiente pipeline:

1. **Limpieza:** Eliminación de `id` (identificador) y `label` (etiqueta binaria) para trabajar exclusivamente sobre la variable multiclase `attack_cat`. Se eliminaron `67,601` registros duplicados, conservando **`107,740` registros únicos**.
2. **División estratificada (70% / 15% / 15%):**
   * **Entrenamiento:** `75,418` registros
   * **Validación:** `16,161` registros
   * **Prueba:** `16,161` registros
3. **Ingeniería y escalado (ajustados únicamente en entrenamiento):**
   * *One-Hot Encoding* sobre variables categóricas (`proto`, `service`, `state`).
   * Eliminación de `6` variables numéricas con correlación absoluta superior a `0.95` (`sbytes`, `dbytes`, `sloss`, `dloss`, `dwin`, `ct_ftp_cmd`).
   * Estandarización mediante `StandardScaler`, generando un vector final de **`185` características**.
4. **Manejo del desbalance:** Cálculo de `class_weight="balanced"` suavizados mediante raíz cuadrada ($\sqrt{w_i}$) para penalizar errores en ataques poco frecuentes sin disparar en exceso las falsas alarmas.

---

## Arquitecturas evaluadas

Los tres modelos fueron compilados con el optimizador **Adam** (`lr=1e-3`), función de pérdida `sparse_categorical_crossentropy`, `batch_size=256`, capa de salida `Dense(10, activation="softmax")` y `EarlyStopping` monitoreando `val_loss` con `restore_best_weights=True`.

| Arquitectura | Estructura y regularización | Parámetros totales | Parámetros entrenables | Parámetros no entrenables |
| :--- | :--- | :---: | :---: | :---: |
| **MLP (Baseline)** | `256 → 128 → 64 → 10` con `ReLU`, `BatchNormalization` y `Dropout` (`0.3`, `0.3`, `0.2`) | 90,954 | 90,186 | 768 |
| **SNN (Autonormalizante)** | `256 → 256 → 128 → 64 → 10` con `lecun_normal`, `SELU` y `AlphaDropout` (`0.10`, `0.10`, `0.05`), sin `BatchNorm` | 155,210 | 155,210 | 0 |
| **Tabular ResNet** | Proyección `Dense(256)` + 2 bloques residuales pre-activados (`BN → ReLU → Dropout(0.3) → Dense(256)` × 2 + `Add`) + `ReduceLROnPlateau` | 318,474 | 315,914 | 2,560 |

---

## Resultados en el conjunto de prueba

Dada la fuerte asimetría entre clases, se priorizaron **F1 Macro** y **Recall Macro** como métricas principales sobre el *Accuracy* global.

| Modelo | Accuracy | F1 Macro | Recall Macro | F1 Weighted | Recall Weighted |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MLP (Baseline)** | 0.7653 | 0.5372 | 0.6355 | 0.7833 | 0.7653 |
| **SNN (Autonormalizante)** | 0.7644 | 0.5425 | 0.6280 | 0.7840 | 0.7644 |
| **Tabular ResNet** | **0.7729** | **0.5437** | **0.6444** | **0.7924** | **0.7729** |

---

## Principales hallazgos

* **Desempeño general:** **Tabular ResNet** obtuvo los mejores resultados globales en todas las métricas (`F1 Macro = 0.5437`, `F1 Weighted = 0.7924`, `Accuracy = 0.7729`), beneficiándose de las conexiones residuales y el ajuste adaptativo de la tasa de aprendizaje (`ReduceLROnPlateau`).
* **Eficiencia de la SNN:** La **Red Neuronal Autonormalizante (SNN)** alcanzó un `F1 Macro` muy cercano (`0.5425`) utilizando menos de la mitad de los parámetros de la ResNet y sin capas de `BatchNormalization`, destacando especialmente en ataques minoritarios como `Backdoor` (`Recall = 0.7783`, `F1 = 0.2678`) y `Worms` (`F1 = 0.2778`).
* **Brecha entre métricas:** La diferencia entre *Accuracy* (`~77%`) y *F1 Macro* (`~54%`) refleja el impacto del desbalance extremo: mientras las clases mayoritarias (`Normal`, `Generic`, `Exploits`) superan `0.77–0.90` en F1, las minoritarias (`Analysis`, `Backdoor`, `Worms`) presentan alta tasa de falsos positivos.
* **Control de sobreajuste:** En los tres modelos, la pérdida de validación (`val_loss`) desciende de manera estable sin divergir al final del entrenamiento.

---

## Estructura del repositorio

```text
.
├── UNSW_NB15_DeepLearning_Clasificacion.ipynb   # Notebook principal reproducible
├── Presentacion_Final.pdf                       # Diapositivas de la entrega final
└── README.md                                    # Documentación del proyecto
