

import os
import re
import pandas as pd
import numpy as np
import spacy
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import joblib
import mlflow
import mlflow.sklearn
import nltk

nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('vader_lexicon')

# CONFIGURACIÓN DE MLflow

def setup_mlflow():
    # Configura la URI de tracking (ajusta la ruta según tu entorno)
    mlflow_tracking_uri = "file:///C:/Users/alda09/Desktop/Challenge_2/mlruns"
    mlflow.set_tracking_uri(mlflow_tracking_uri)
    # Define el nombre del experimento
    mlflow.set_experiment("Glassdoor_Sentiment_Analysis")


# FUNCIONES DE PREPROCESAMIENTO

def limpiar_texto(texto):
    """Limpia el texto:
       - Convierte a minúsculas
       - Elimina URLs, números, signos de puntuación y espacios extra"""
    if not isinstance(texto, str):
        return ""
    texto = texto.lower()
    texto = re.sub(r'http\S+|www\S+|https\S+', '', texto, flags=re.MULTILINE)
    texto = re.sub(r'\d+', '', texto)
    texto = re.sub(r'[^\w\s]', '', texto)  # elimina signos de puntuación
    texto = re.sub(r'\s+', ' ', texto).strip()
    return texto

def eliminar_stopwords(texto, lang='english'):
    """Elimina palabras vacías según el idioma indicado."""
    stop_words = set(stopwords.words(lang))
    palabras = word_tokenize(texto)
    return ' '.join([palabra for palabra in palabras if palabra not in stop_words])
    
# Carga el modelo de spaCy para la lematización
nlp = spacy.load("en_core_web_sm")
def lematizar_texto(texto):
    """Lematiza el texto usando spaCy."""
    doc = nlp(texto)
    return ' '.join([token.lemma_ for token in doc if not token.is_punct and not token.is_space])

def tokenizar(texto):
    """Tokeniza el texto."""
    if not isinstance(texto, str):
        return []
    return word_tokenize(texto)

# Funciones para filtrar palabras positivas y negativas (usando VADER)
sid = SentimentIntensityAnalyzer()
def filtrar_palabras_positivas(texto):
    palabras_positivas = [palabra for palabra in texto.split() if sid.polarity_scores(palabra)['compound'] > 0.5]
    return ' '.join(palabras_positivas)

def filtrar_palabras_negativas(texto):
    palabras_negativas = [palabra for palabra in texto.split() if sid.polarity_scores(palabra)['compound'] < -0.5]
    return ' '.join(palabras_negativas)

# Función para graficar y guardar la matriz de confusión
def plot_confusion_matrix(cm, title, filename):
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='g', cmap='Blues')
    plt.xlabel("Predicción")
    plt.ylabel("Objetivo")
    plt.title(title)
    plt.savefig(filename)
    plt.close()

# PIPELINE COMPLETO CON MLflow

def run_pipeline():
    # Configuración de MLflow
    setup_mlflow()
    
    # Iniciar una ejecución en MLflow
    with mlflow.start_run(run_name="Sentiment_Analysis_Run") as run:
        # Registro de parámetros importantes
        mlflow.log_param("sample_size", 10000)
        mlflow.log_param("tfidf_max_features", 2000)
        mlflow.log_param("logistic_regression_max_iter", 500)
        
        # 1. CARGA DE DATOS
        data_path = r"C:\Users\alda09\Desktop\Challenge_2\muestra.csv"
        df = pd.read_csv(data_path, sep=",")
        
        # Renombrar columna 'title' a 'review' y eliminar filas nulas en 'review'
        df.rename(columns={"title": "review"}, inplace=True)
        df = df.dropna(subset=["review"])
        
        # 2. PREPROCESAMIENTO DE TEXTO
        df['review_lim'] = df['review'].apply(limpiar_texto)
        df['review_wst'] = df['review_lim'].apply(eliminar_stopwords)
        df['review_lem'] = df['review_wst'].apply(lematizar_texto)
        df['review_tok'] = df['review_lem'].apply(tokenizar)
        
        # 3. ANÁLISIS DE SENTIMIENTO CON VADER
        # Se utiliza el texto original para un análisis de sentimiento más preciso
        df['scores'] = df['review'].apply(lambda x: sid.polarity_scores(x))
        df['compound'] = df['scores'].apply(lambda score_dict: score_dict['compound'])
        df['Flag'] = df['compound'].apply(lambda c: 'pos' if c >= 0 else 'neg')
        # Se crea la variable target: 1 = positivo, 0 = negativo
        df['target'] = df['Flag'].apply(lambda x: 1 if x == 'pos' else 0)
        
        # 3.1. EXPLORACIÓN Y REGISTRO DE ARTEFACTOS EXPLORATORIOS
        # Distribución de sentimientos en el dataset
        plt.figure(figsize=(6,4))
        sns.countplot(x=df['Flag'], order=['pos', 'neg'], palette="Set2")
        plt.title("Distribución de Sentimientos")
        plt.xlabel("Sentimiento")
        plt.ylabel("Frecuencia")
        plt.savefig("sentiment_distribution.png")
        plt.close()
        mlflow.log_artifact("sentiment_distribution.png")
        
        # Generar Nube de Palabras Positivas
        df['review_pos'] = df['review_lem'].apply(filtrar_palabras_positivas)
        positive_text = " ".join(df['review_pos'].values)
        wc_pos = WordCloud(width=800, height=400, background_color='white').generate(positive_text)
        plt.figure(figsize=(10,6))
        plt.imshow(wc_pos, interpolation='bilinear')
        plt.axis("off")
        plt.title("Nube de Palabras Positivas")
        plt.savefig("wordcloud_positive.png")
        plt.close()
        mlflow.log_artifact("wordcloud_positive.png")
        
        # Generar Nube de Palabras Negativas
        df['review_neg'] = df['review_lem'].apply(filtrar_palabras_negativas)
        negative_text = " ".join(df['review_neg'].values)
        wc_neg = WordCloud(width=800, height=400, background_color='white').generate(negative_text)
        plt.figure(figsize=(10,6))
        plt.imshow(wc_neg, interpolation='bilinear')
        plt.axis("off")
        plt.title("Nube de Palabras Negativas")
        plt.savefig("wordcloud_negative.png")
        plt.close()
        mlflow.log_artifact("wordcloud_negative.png")
        
        # 4. CREACIÓN DEL DATASET PARA MODELAR
        df_model = df[['review_lem', 'Flag', 'target']]
        
        # 5. DIVISIÓN DEL DATASET
        df_train, df_test = train_test_split(df_model, test_size=0.25, random_state=42)
        
        # 6. CONVERSIÓN DEL TEXTO A REPRESENTACIÓN NUMÉRICA CON TF-IDF
        vectorizer = TfidfVectorizer(max_features=2000)
        X_train = vectorizer.fit_transform(df_train['review_lem'])
        X_test = vectorizer.transform(df_test['review_lem'])
        y_train = df_train['target']
        y_test = df_test['target']
        
        # 7. ENTRENAMIENTO DEL MODELO CON REGRESIÓN LOGÍSTICA
        model = LogisticRegression(max_iter=500)
        model.fit(X_train, y_train)
        
        # 8. EVALUACIÓN DEL MODELO
        train_acc = model.score(X_train, y_train)
        test_acc = model.score(X_test, y_test)
        mlflow.log_metric("train_accuracy", train_acc)
        mlflow.log_metric("test_accuracy", test_acc)
        
        # Generar y registrar el reporte de clasificación
        y_pred = model.predict(X_test)
        report = classification_report(y_test, y_pred)
        with open("classification_report.txt", "w") as f:
            f.write(report)
        mlflow.log_artifact("classification_report.txt")
        
        # Matriz de confusión para el conjunto de entrenamiento
        cm_train = confusion_matrix(y_train, model.predict(X_train), normalize='true')
        plot_confusion_matrix(cm_train, "Matriz de Confusión - Entrenamiento", "cm_train.png")
        mlflow.log_artifact("cm_train.png")
        
        # Matriz de confusión para el conjunto de prueba
        cm_test = confusion_matrix(y_test, y_pred, normalize='true')
        plot_confusion_matrix(cm_test, "Matriz de Confusión - Prueba", "cm_test.png")
        mlflow.log_artifact("cm_test.png")
        
        # 9. REGISTRO DEL MODELO Y DEL VECTORIZADOR
        mlflow.sklearn.log_model(model, "sentiment_model")
        joblib.dump(vectorizer, "tfidf_vectorizer.pkl")
        mlflow.log_artifact("tfidf_vectorizer.pkl")
        
        # Mostrar resultados en consola
        print(f"Modelo entrenado y registrado en MLflow. Run ID: {run.info.run_id}")
        print(f"Train Accuracy: {train_acc}, Test Accuracy: {test_acc}")
        
        # 10. PRUEBAS CON NUEVAS FRASES
        prueba = [
            "great company to work for",
            "poor management and low salary",
            "excellent benefits and work-life balance",
            "not recommended"
        ]
        X_new = vectorizer.transform(prueba)
        predictions = model.predict(X_new)
        for i, frase in enumerate(prueba):
            sentiment = "Positivo" if predictions[i] == 1 else "Negativo"
            print(f"El Comentario: '{frase}' es: {sentiment}")

if __name__ == "__main__":
    run_pipeline()