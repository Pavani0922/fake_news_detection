import pickle
from flask import Flask, request, render_template

# Initialize Flask app
app = Flask(__name__)

# Load trained model and vectorizer
with open("model/fake_news_model.pkl", "rb") as model_file:
    model = pickle.load(model_file)

with open("model/vectorizer.pkl", "rb") as vectorizer_file:
    vectorizer = pickle.load(vectorizer_file)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    print("\n🚀 DEBUG: Received request data ->", request.form)  # Debugging request data

    if 'news' not in request.form:
        return "❌ Error: 'news' field is missing in form submission!", 400  # Return error if missing

    news_text = request.form['news']  # Extract input text
    news_tfidf = vectorizer.transform([news_text])  # Convert to TF-IDF
    prediction = model.predict(news_tfidf)[0]  # Predict

    result = "FAKE" if prediction == 1 else "REAL"
    
    print(f"🔍 Prediction: {result}")  # Debugging Prediction Output
    return render_template('index.html', prediction_text=f"News is: {result}")

if __name__ == '__main__':
    app.run(debug=True)
