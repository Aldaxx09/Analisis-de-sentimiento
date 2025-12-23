# Análisis de sentimientos en comentarios de Glassdoor

Este proyecto utiliza un gran conjunto de datos extraído de Glassdoor Job Reviews (más de 8 millones de observaciones). Los datos contienen descripciones de puestos de trabajo y evaluaciones basadas en criterios como equilibrio entre vida laboral y personal, ingresos, cultura, entre otros. Para este proyecto se extrajo una muestra de 10,000 filas para facilitar el análisis y el procesamiento.
https://www.kaggle.com/datasets/davidgauthier/glassdoor-job-reviews-2

### Librerías necesarias

- pip install pandas numpy spacy nltk scikit-learn wordcloud seaborn mlflow
  python -m spacy download en_core_web_sm

## Estructura general

### 1. Carga de Datos

- Descripción:
  Se carga el archivo muestra.csv que contiene la muestra de 10,000 observaciones obtenidas del dataset completo.
- Operaciones Realizadas:
- Renombrar la columna title a review para estandarizar el nombre.
- Eliminación de filas con datos nulos en las columnas de texto.
- Resultados:
  Se obtiene un DataFrame con 10,000 filas y las columnas relevantes para el análisis.

### 2. Preprocesamiento de Texto

- Funciones Aplicadas (en secuencia):
- Limpieza del texto (limpiar_texto):
  Convierte el texto a minúsculas y elimina:
- URLs
- Signos de puntuación
- Números
- Espacios en blanco múltiples y caracteres especiales
- Eliminación de Stopwords (eliminar_stopwords):
  Utiliza NLTK para eliminar palabras vacías (stopwords) en inglés.
  Nota: Se utiliza el parámetro lang='english' para asegurar que se use el corpus correcto.
- Lematización (lematizar_texto):
  Emplea SpaCy (en_core_web_sm) para reducir las palabras a su forma base.
- Tokenización (tokenizar):
  Divide el texto en una lista de palabras o tokens.
- Resultados Almacenados en Nuevas Columnas:
- review_lim → Texto limpio tras la función de limpieza.
- review_wst → Texto sin stopwords.
- review_lem → Texto lematizado y que se utilizará para la vectorización y el entrenamiento del modelo.
- review_tok → Tokenización del texto lematizado.

### 3. Análisis de Sentimiento con VADER

- Herramienta Utilizada:
  nltk.sentiment.vader.SentimentIntensityAnalyzer
- Operaciones Realizadas:
- Se aplica el analizador a la columna review (texto original) para obtener la puntuación.
- Se extrae la puntuación compound y se almacena en la columna compound.
- Se crea la columna Flag, donde:
- Si la puntuación compound es mayor o igual a 0, la reseña es clasificada como "pos" (positiva).
- Si es menor a 0, se clasifica como "neg" (negativa).
- Se genera una variable objetivo target:
- 1 para reseñas positivas.
- 0 para reseñas negativas.

### 4. Vectorización y Modelado

- Vectorización:
  Se utiliza TfidfVectorizer (con máximo de 2000 características) para transformar el texto lematizado (review_lem) en una representación numérica.
- División del Dataset:
  Se divide el conjunto de datos en:
- Conjunto de entrenamiento.
- Conjunto de prueba. Utilizando train_test_split.
- Modelo:
  Se entrena un modelo de Regresión Logística (LogisticRegression) con un límite de 500 iteraciones.
- Evaluación:
- Se calcula la Exactitud (accuracy) tanto en entrenamiento como en prueba.
- Se genera la Matriz de Confusión para visualizar el desempeño.
- Se obtiene el reporte de clasificación.

### 5. MLOps con MLflow

- Objetivos de la Integración de MLflow:
- Registro de Parámetros:
  Se registran parámetros importantes del experimento (por ejemplo, el tamaño de la muestra, parámetros del TF-IDF, y configuración del modelo).
- Registro de Métricas:
  Se guardan métricas de desempeño, como la exactitud tanto en entrenamiento como en prueba.
- Registro de Artefactos:
  Se almacenan artefactos como:
- Reportes de clasificación en formato de texto.
- Gráficos:
- Distribución de los sentimientos (flag).
- Nubes de palabras para términos positivos y negativos.
- Matrices de confusión (tanto para entrenamiento como para prueba).
- Registro del Modelo:
  Se guarda el modelo entrenado y el objeto vectorizador usando mlflow.sklearn.log_model y joblib.dump, respectivamente, para asegurar la reproducibilidad.

### 6. Pruebas con Nuevas Frases

- Descripción:
  Se evalúa el modelo aplicándolo a un conjunto de nuevas frases de prueba (por ejemplo, "great company to work for", "poor management and low salary", etc.).
  y que todo este en formato markdown
