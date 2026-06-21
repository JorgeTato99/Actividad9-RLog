# Actividad 9 — Regresión Logística

**Curso:** TC5053 — Ciencia y analítica de datos
**Programa:** Maestría en Inteligencia Artificial Aplicada (MNA), Tecnológico de Monterrey
**Profesora:** Grettel Barceló Alonso
**Autor:** Jorge Hernández Montero (A01733616)

## Descripción

Construcción y evaluación comparativa de tres modelos de **regresión logística** sobre un dataset clínico de cáncer de mama (`breast_cancer.csv`, 569 pacientes × 31 variables, UCI Machine Learning Repository) cuya variable objetivo es `diagnosis` (Benigno = 0, Maligno = 1). El trabajo recorre el flujo completo de un proyecto de clasificación binaria: **análisis univariado** (estadística descriptiva con asimetría y curtosis), **análisis bivariado** (distribución de la clase, *pairplot* de variables físicas e histogramas apilados de variables morfológicas con discriminación visual entre clases), **gestión de multicolinealidad** (identificación iterativa de pares con `|r| > 0.9`, eliminación de variables `_worst` y reducción geométrica de `radius`/`perimeter`/`area` a una sola medida), **construcción de tres pipelines comparables** (drop de correlacionadas, PCA con criterio del 90 % de varianza, normalización Yeo-Johnson), **interpretación de los coeficientes** del mejor predictor lineal y **evaluación del mejor modelo** con matriz de confusión, curva ROC y análisis de la distribución de probabilidades predichas, cerrando con una reflexión clínica sobre el umbral de decisión adecuado para un sistema de diagnóstico médico.

## Contenido del repositorio

```
Actividad9-RLog/
├── Actividad9RLog.ipynb       # Libreta resuelta y ejecutada
├── breast_cancer.csv          # Dataset (569 registros × 32 columnas)
├── requirements.txt           # Dependencias mínimas
├── .gitignore
└── README.md
```

## Cómo ejecutar

1. (Opcional) Crear un entorno virtual:
   ```bash
   python -m venv .venv
   source .venv/bin/activate      # Linux / macOS
   .venv\Scripts\activate         # Windows
   ```
2. Instalar dependencias:
   ```bash
   pip install -r requirements.txt
   ```
3. Abrir la libreta:
   ```bash
   jupyter notebook Actividad9RLog.ipynb
   ```
   Y ejecutar todas las celdas en orden (`Cell ▸ Run All`).

> La libreta carga `breast_cancer.csv` con ruta relativa, por lo que el archivo debe permanecer en la misma carpeta que la libreta.

## Estructura de la resolución

| # | Etapa | Acción principal |
|---|-------|-----------------|
| 1 | Análisis inicial y univariado | `id` como índice, `info()`, faltantes, duplicados, `describe` con `skew`/`kurt` |
| 2 | Análisis bivariado | Barras % de `diagnosis`, *pairplot* de variables físicas `_mean` y histogramas apilados de morfológicas `_mean` con conclusión en cada gráfico |
| 3 | Correlación | Copia exploratoria, identificación iterativa de pares > 0.9, eliminación de `_worst` y reducción geométrica `radius`/`perimeter`/`area` |
| 4 | Preparación + métricas | `y = diagnosis` (B = 0, M = 1), `train_test_split(0.8/0.2, random_state=1)` y función `evaluate_model` |
| 5 | Modelo `Correlation_Clean` | `ColumnTransformer` con `drop` + `remainder='passthrough'` + `LogisticRegression` |
| 6 | Modelo `Standard_PCA` | `StandardScaler` + `PCA(n_components=0.90)` + `LogisticRegression` |
| 7 | Modelo `Correlation_Yeo` | `preprocessing` + `PowerTransformer('yeo-johnson')` + `LogisticRegression` |
| 8 | Importancia de variables | Coeficientes del modelo Yeo, top 10 más influyentes en `barplot` horizontal respetando el signo |
| 9 | Desempeño del mejor modelo | `DataFrame` de métricas, matriz de confusión y curva ROC con interpretaciones |
| 10 | Probabilidades y umbral | Histogramas superpuestos por clase real y reflexión clínica sobre el umbral de decisión |

## Hallazgos destacados

| # | Hallazgo |
|---|----------|
| 1 | El dataset está **completamente limpio** (0 faltantes, 0 duplicados) con un leve desbalance (62.74 % benignos / 37.26 % malignos) |
| 2 | `concavity_mean` y `concave points_mean` muestran la **mejor separación visual** entre clases, anticipando que serán los predictores más informativos; en contraste, `fractal_dimension_mean` apenas discrimina |
| 3 | El dataset original presenta **21 pares de variables con `\|r\| > 0.9`**: tras eliminar las 10 columnas `_worst` y las 4 derivadas geométricas (`perimeter` y `area` en `_mean` y `_se`), el conjunto queda con **16 predictores independientes** sin pares por encima del umbral |
| 4 | La decisión de conservar `radius` (en lugar de `perimeter` o `area`) se justifica por geometría: `perimeter ≈ 2π·radius` y `area ≈ π·radius²` son derivaciones directas del radio, que además es la medida más interpretable clínicamente |
| 5 | El **modelo PCA (`Standard_PCA`) emplea sólo 7 componentes principales** para acumular el 90 % de la varianza, comprimiendo las 30 variables originales en un espacio de dimensión 7 |
| 6 | Comparativa de los tres modelos sobre el conjunto de prueba: **`Standard_PCA` alcanza el mejor recall (0.9762)**, mientras que `Correlation_Yeo` logra **precision perfecta (1.0)** con un recall ligeramente menor (0.9524); ambos superan a `Correlation_Clean` (recall 0.8333) |
| 7 | El **AUC ≈ 0.99** de la curva ROC confirma una capacidad discriminativa casi perfecta: las distribuciones de probabilidad predicha están muy separadas entre clases |
| 8 | En un contexto clínico de diagnóstico oncológico, el **recall es la métrica crítica**; el umbral por defecto de 0.5 podría disminuirse a ~0.30 para capturar potenciales falsos negativos al precio de algunos falsos positivos adicionales (que se confirmarían con biopsia) |

## Reflexión

Esta actividad sintetiza el flujo completo de un proyecto de modelado supervisado: del análisis exploratorio inicial al diseño de pipelines reproducibles y a la interpretación clínica del resultado. La elección de tres estrategias de preprocesamiento (drop directo, PCA y Yeo-Johnson) ilustra que **no hay un único camino correcto**: cada técnica tiene un perfil distinto de recall, precision y accuracy, y la "mejor" depende del costo asimétrico de los errores. En oncología, donde un falso negativo significa dejar pasar un cáncer y un falso positivo se descarta con pruebas adicionales, la métrica que dirige la decisión es el **recall**, y por eso el modelo `Standard_PCA` —el de mayor sensibilidad— se selecciona como referencia para la evaluación detallada (matriz de confusión y curva ROC). La reflexión final sobre el umbral confirma que el clasificador entrega probabilidades calibradas: bajar el umbral por debajo de 0.5 es una palanca operativa simple y barata para priorizar la sensibilidad cuando el dominio lo exige.

## Fuente de los datos

Dataset **Breast Cancer Wisconsin (Diagnostic)** del [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), que recopila 569 muestras de biopsias de tumores mamarios con 30 variables morfológicas extraídas de imágenes (radio, textura, perímetro, área, suavidad, compacidad, concavidad, puntos cóncavos, simetría y dimensión fractal, cada una en sus variantes media, error estándar y peor valor).

## Material de referencia

- Wolberg, W. H., Street, N., & Mangasarian, O. L. (1995). [*Breast Cancer Wisconsin (Diagnostic)* Data Set](https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+%28Diagnostic%29). UCI Machine Learning Repository.
- McKinney, W. (2022). *Python for Data Analysis* (3rd ed.). O'Reilly Media. Capítulo 12 — *Introduction to Modeling Libraries in Python*.
- `scikit-learn` — documentación de [`LogisticRegression`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html), [`ColumnTransformer`](https://scikit-learn.org/stable/modules/generated/sklearn.compose.ColumnTransformer.html), [`Pipeline`](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html), [`PowerTransformer`](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.PowerTransformer.html) y [`roc_curve`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_curve.html).

## Declaración de uso de IA

Anthropic. (2026). *Claude Opus 4.7 1M* [Modelo de lenguaje grande], utilizado para dudas sobre los temas abordados y ayuda con el código. https://claude.ai/
