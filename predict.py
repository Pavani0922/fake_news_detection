import pickle
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# Load trained model
with open("model/fake_news_model.pkl", "rb") as model_file:
    model = pickle.load(model_file)

# Load vectorizer
with open("model/vectorizer.pkl", "rb") as vectorizer_file:
    vectorizer = pickle.load(vectorizer_file)

def predict_fake_news(news_title):
    """
    Predict whether a given news title is FAKE (1) or REAL (0).
    """
    print("\n🚀 DEBUG: Received news for prediction:", news_title)

    # Convert input title into vectorized form
    title_tfidf = vectorizer.transform([news_title])

    # 🛑 Check TF-IDF vector shape
    print("\n🔹 TF-IDF vector shape:", title_tfidf.shape)

    # Predict using trained model
    prediction = model.predict(title_tfidf)

    # 🛑 Print raw prediction output
    print("\n🔹 Raw Model Prediction:", prediction)

    # Return human-readable prediction
    return "FAKE" if prediction[0] == 1 else "REAL"

# Example test case
if __name__ == "__main__":
    sample_news = "China says sanctions won't help as Trump targets Venezuela"
    result = predict_fake_news(sample_news)
    print("\n🎯 Prediction Result:", result)
