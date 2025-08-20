import pandas as pd
import numpy as np
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

print("\n🚀 DEBUG: Script started...")  # Confirm script execution

# Load datasets
fake = pd.read_csv("data/Fake.csv")
real = pd.read_csv("data/True.csv")

print("\n✅ Fake news dataset loaded successfully! Shape:", fake.shape)
print("\n✅ Real news dataset loaded successfully! Shape:", real.shape)

# Assign labels
fake['label'] = 1  # FAKE news
real['label'] = 0  # REAL news

print("\n🔹 Fake news sample:")
print(fake[['title', 'label']].head())

print("\n🔹 Real news sample:")
print(real[['title', 'label']].head())

# Combine datasets and shuffle
all_data = pd.concat([fake, real]).sample(frac=1, random_state=42).reset_index(drop=True)

# 🛑 Check label distribution before training
print("\n🔹 Label distribution (Fake = 1, Real = 0) BEFORE balancing:")
print(all_data['label'].value_counts())

# Split into features and labels
X = all_data['title']  # Using only headlines for training
y = all_data['label']

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 🛑 Check label distribution after splitting
print("\n🔹 Label distribution in training set:")
print(pd.Series(y_train).value_counts())

# Convert text data into TF-IDF features
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("\n🚀 DEBUG: Vectorization completed!")
print("\n🔹 Sample TF-IDF vector shape:", X_train_tfidf.shape)

# Train Logistic Regression classifier with class weighting
model = LogisticRegression(max_iter=1000, class_weight='balanced')
model.fit(X_train_tfidf, y_train)

print("\n✅ Model training completed!")

# Evaluate model accuracy
accuracy = model.score(X_test_tfidf, y_test)
print(f"\n🎯 Model Accuracy: {accuracy:.2%}")

# Save trained model and vectorizer
with open("model/fake_news_model.pkl", "wb") as model_file:
    pickle.dump(model, model_file)

with open("model/vectorizer.pkl", "wb") as vectorizer_file:
    pickle.dump(vectorizer, vectorizer_file)

print("\n✅ Model trained and saved successfully!")
