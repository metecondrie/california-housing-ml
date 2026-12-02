# Predicción del Valor de Viviendas en California (Machine Learning)

Proyecto integrador de Machine Learning (Regresión) orientado a estimar el valor medio de las viviendas por bloque censal en California, aplicando buenas prácticas de preprocesamiento sin Data Leakage, ingeniería de características, validación cruzada, optimización de hiperparámetros y validación espacial complementaria.

## 1. Descripción del Problema y Dataset

- **Tipo de problema:** Regresión supervisada.
- **Variable objetivo:** `median_house_value` (valor medio de las viviendas por bloque censal, en USD).
- **Fuente:** California Housing Prices (Kaggle) — datos del censo de California de 1990 (Pace & Barry, 1997).
- **Dimensiones:** 20.640 registros y 10 columnas (9 numéricas y 1 categórica nominal: `ocean_proximity`).
- **Hallazgos iniciales del EDA:**
  - 207 valores faltantes (1,00%) concentrados exclusivamente en `total_bedrooms`, sin registros duplicados.
  - Alta correlación lineal entre `median_income` y el valor objetivo ($r \approx 0{,}69$).
  - Fuerte multicolinealidad entre totales poblacionales del bloque (`total_rooms`, `total_bedrooms`, `households`).
  - Censura superior en el censo original: `median_house_value` presenta un tope en 500.001 USD y `housing_median_age` en 52 años.

## 2. Metodología y Arquitectura del Pipeline

Para garantizar reproducibilidad y evitar cualquier fuga de datos (Data Leakage) durante la división entrenamiento/prueba (80/20, `random_state=42`) y la validación cruzada, todas las transformaciones se encapsularon dentro de un `Pipeline` y `ColumnTransformer` de `scikit-learn`:

1. **Imputación:** `SimpleImputer(strategy="median")` ajustado exclusivamente sobre cada fold de entrenamiento.
2. **Ingeniería de características (`FunctionTransformer`):** creación de tres proporciones representativas de cada bloque censal:
   - `rooms_per_household = total_rooms / households`
   - `bedrooms_per_room = total_bedrooms / total_rooms`
   - `population_per_household = population / households`
3. **Escalado y codificación:** `StandardScaler` para atributos numéricos y `OneHotEncoder(handle_unknown="ignore")` para `ocean_proximity`.

## 3. Resultados y Evaluación de Modelos

### 3.1. Comparativa en Validación Cruzada (5-Fold CV sobre entrenamiento)

| Modelo | RMSE Train (CV) | RMSE Val (CV) | MAE Val (CV) | R² Val (CV) | Diagnóstico |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Regresión Lineal | 67.843,72 USD | 68.050,11 USD | 49.091,63 USD | 0,65 | Underfitting (no captura no linealidad espacial) |
| Árbol de Decisión (sin poda) | 0,00 USD | 69.662,00 USD | 44.823,36 USD | 0,64 | Overfitting severo |
| Random Forest (base) | 18.766,41 USD | 50.272,01 USD | 32.852,16 USD | 0,81 | Mejor equilibrio sesgo-varianza |

> **Nota sobre Feature Engineering:** En la configuración base de `RandomForestRegressor` (sin ajuste de hiperparámetros), el conjunto sin ratios obtuvo un RMSE de 49.453,72 USD ($R^2 = 0{,}8170$) frente a 50.272,01 USD ($R^2 = 0{,}8109$) con ratios. Dado que la diferencia (~818 USD) es inferior a la desviación estándar entre folds (~1.030 USD), no se extraen conclusiones definitivas aisladas sobre su impacto sin considerar la variabilidad de la validación y la regularización posterior.

### 3.2. Modelo Final Optimizado (`GridSearchCV`) en Conjunto de Prueba (Test)

Tras ajustar `max_depth`, `min_samples_leaf` y `max_features` mediante `GridSearchCV`, el `RandomForestRegressor` optimizado alcanzó en el conjunto de prueba intacto:

- **MAE:** ~32.259 USD
- **RMSE:** ~48.649 USD
- **$R^2$:** 0,82

### 3.3. Validación Espacial Complementaria (`KMeans` + `GroupKFold`)

Para evaluar la sensibilidad geográfica del modelo, se agruparon las coordenadas (`longitude`, `latitude`) en 5 macro-regiones mediante `KMeans` y se aplicó `GroupKFold(n_splits=5)`:

- **RMSE Espacial:** ~76.909 USD
- **$R^2$ Espacial:** negativo

**Salvedad metodológica:** Dado que la evaluación aleatoria (holdout) y la evaluación espacial (`GroupKFold`) utilizan esquemas de partición y composiciones distintas, la brecha no debe atribuirse a una única causa; sin embargo, constituye una señal clara de dependencia geográfica que condiciona la extrapolación del modelo a regiones no representadas en el entrenamiento.

## 4. Alcance, Limitaciones y Próximos Pasos

- **Unidad de análisis:** Los datos corresponden a valores agregados por bloques censales de 1990, no a propiedades individuales actuales. El modelo sirve como referencia territorial y no equivale a tasar una vivienda puntual.
- **Tope censal:** El límite superior de 500.001 USD concentra los mayores errores residuales, especialmente en zonas costeras de alto valor (San Francisco y Los Ángeles).
- **Mejoras futuras:**
  - Contrastar `KFold(5)` vs. `GroupKFold(5)` bajo el mismo esquema simétrico de partición.
  - Incorporar distancias explícitas a centros urbanos y a la línea costera.
  - Evaluar algoritmos de Gradient Boosting (`HistGradientBoostingRegressor`, XGBoost, LightGBM) y estrategias específicas para registros censurados.

## 5. Estructura del Repositorio y Ejecución

```text
.
├── TPI_Machine_Learning_Ongaro_Alejo.ipynb   # Notebook completo (EDA, Pipeline, Modelado y Análisis)
├── housing.csv                               # Dataset original (respaldo local)
└── README.md                                 # Documentación técnica del proyecto
```

### Requisitos

- Python 3.10+
- `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `kagglehub`

El cuaderno descarga automáticamente el dataset desde Kaggle mediante `kagglehub` y puede ejecutarse de punta a punta en Google Colab sin configuración adicional.

**Autor:** Alejo Saul Omentari Ongaro
**Contexto:** Trabajo Práctico Integrador — Machine Learning (Talento Tech, GCBA)
