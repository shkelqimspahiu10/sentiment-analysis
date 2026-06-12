import pandas as pd
import numpy as np
import nltk
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)
from nltk.corpus import stopwords

STOP_WORDS = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOP_WORDS]
    return " ".join(tokens)

def train_model(path):
    df = pd.read_csv(path)
    df["clean_review"] = df["review"].apply(clean_text)

    vectorizer = TfidfVectorizer(max_features=500)
    X = vectorizer.fit_transform(df["clean_review"])
    y = df["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))

    joblib.dump(model, "sentiment_model.pkl")
    joblib.dump(vectorizer, "vectorizer.pkl")
    print("Model saved.")

    return model, vectorizer

def predict_sentiment(text, model, vectorizer):
    clean = clean_text(text)
    vec = vectorizer.transform([clean])
    prediction = model.predict(vec)[0]
    probabilities = model.predict_proba(vec)[0]
    classes = model.classes_
    prob_dict = {cls: round(float(prob), 4) for cls, prob in zip(classes, probabilities)}
    return prediction, prob_dict

if __name__ == "__main__":
    model, vectorizer = train_model("reviews.csv")
    test_reviews = [
        "This product is absolutely amazing!",
        "Terrible quality, broke immediately.",
        "It's okay, nothing special.",
    ]
    for review in test_reviews:
        prediction, probs = predict_sentiment(review, model, vectorizer)
        print(f"Review: {review}")
        print(f"Sentiment: {prediction} | Probabilities: {probs}\n")
        