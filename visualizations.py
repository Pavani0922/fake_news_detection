import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from sklearn.metrics import confusion_matrix, roc_curve, auc

def load_data():
    """Load fake and real news datasets"""
    fake = pd.read_csv("data/Fake.csv")
    real = pd.read_csv("data/True.csv")

    fake['label'] = 1  # Fake news
    real['label'] = 0  # Real news

    all_data = pd.concat([fake, real]).sample(frac=1, random_state=42).reset_index(drop=True)
    return all_data, fake, real

def load_model():
    """Load trained model and vectorizer"""
    with open("model/fake_news_model.pkl", "rb") as model_file:
        model = pickle.load(model_file)
    
    with open("model/vectorizer.pkl", "rb") as vectorizer_file:
        vectorizer = pickle.load(vectorizer_file)
    
    return model, vectorizer

def plot_label_distribution(data):
    """Plot distribution of Fake vs Real news"""
    plt.figure(figsize=(6, 4))
    sns.countplot(x=data['label'], palette=["blue", "red"])
    plt.xticks(ticks=[0, 1], labels=["Real", "Fake"])
    plt.title("Distribution of Fake vs Real News")
    plt.xlabel("News Type")
    plt.ylabel("Count")
    plt.show()

def plot_wordcloud(fake, real):
    """Generate word clouds for Fake and Real news"""
    fake_text = " ".join(fake["title"])
    real_text = " ".join(real["title"])

    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.imshow(WordCloud(width=500, height=300, background_color="black").generate(fake_text))
    plt.title("Fake News Word Cloud")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(WordCloud(width=500, height=300, background_color="black").generate(real_text))
    plt.title("Real News Word Cloud")
    plt.axis("off")

    plt.show()

def plot_confusion_matrix(y_true, y_pred):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Real", "Fake"], yticklabels=["Real", "Fake"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.show()

def plot_roc_curve(y_true, y_prob):
    """Plot ROC curve"""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 4))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label="ROC curve (AUC = %0.2f)" % roc_auc)
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.show()

def plot_top_tfidf_features(vectorizer, model):
    """Plot top important words from TF-IDF model"""
    feature_names = np.array(vectorizer.get_feature_names_out())
    sorted_indices = np.argsort(model.coef_[0])
    top_fake_words = feature_names[sorted_indices[-20:]]
    top_real_words = feature_names[sorted_indices[:20]]

    plt.figure(figsize=(10, 5))
    plt.barh(top_fake_words, model.coef_[0][sorted_indices[-20:]], color="red", label="Fake News Words")
    plt.barh(top_real_words, model.coef_[0][sorted_indices[:20]], color="blue", label="Real News Words")
    plt.xlabel("Importance")
    plt.title("Top Words Indicating Fake and Real News")
    plt.legend()
    plt.show()

def generate_visualizations():
    """Main function to generate all visualizations"""
    # Load data and model
    all_data, fake, real = load_data()
    model, vectorizer = load_model()

    # Transform data
    X_tfidf = vectorizer.transform(all_data['title'])
    y_pred = model.predict(X_tfidf)
    y_prob = model.predict_proba(X_tfidf)[:, 1]

    # Generate plots
    plot_label_distribution(all_data)
    plot_wordcloud(fake, real)
    plot_confusion_matrix(all_data['label'], y_pred)
    plot_roc_curve(all_data['label'], y_prob)
    plot_top_tfidf_features(vectorizer, model)

# Run visualizations
if __name__ == "__main__":
    generate_visualizations()
