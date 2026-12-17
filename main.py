"""
Product Review Sentiment Analysis ML Application
------------------------------------------------
Beginner-friendly machine learning project using Python, Pandas, NumPy,
Scikit-learn, and Matplotlib. Compatible with Google Colab and VS Code.
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix, classification_report,
)


# ---------------------------------------------------------------------------
# 1. Create a sample CSV dataset if none exists (great for Google Colab)
# ---------------------------------------------------------------------------
def create_sample_dataset(csv_path: str) -> None:
    """Create a sample product_reviews.csv file if it is not already present."""
    sample_data = {
        "review": [
            "Amazing product! Works exactly as advertised and arrived super fast.",
            "Absolutely love this! The build quality is solid and worth every penny.",
            "Great value for the price. Easy to set up and very reliable.",
            "Exceeded my expectations. Battery life lasts all day without any issues.",
            "Super comfortable and stylish. I have already recommended it to my friends.",
            "Fantastic customer service and the item works flawlessly right out of the box.",
            "Very happy with this purchase. Crisp sound and smooth performance.",
            "Best purchase I have made this year. Durable and easy to clean.",
            "Five stars! Fits perfectly and feels very premium.",
            "Lightweight, fast, and dependable. Exactly what I needed for work.",
            "Impressive quality for a budget price. Would definitely buy again.",
            "The setup took less than two minutes and everything runs smoothly.",
            "Really pleased with the sleek design and quiet operation.",
            "Works like a charm! No glitches or problems after two weeks of daily use.",
            "High quality materials and thoughtful packaging. Very satisfied.",
            "Good performance overall and very intuitive controls.",
            "Delivers great results every time. Worth the upgrade!",
            "Fast shipping and the product looks even better in person.",
            "Sturdy construction and very comfortable to hold for long periods.",
            "Love how compact and portable it is. Perfect for travel.",
            "Brilliant product! Solved my problem immediately.",
            "Very responsive and accurate. I am thoroughly impressed.",
            "Nice finish, quiet motor, and easy to maintain.",
            "Great gift idea. My family uses it every single day.",
            "Excellent performance and zero complaints so far.",
            "Reliable, affordable, and well designed. Two thumbs up!",
            "Super bright display and very user friendly interface.",
            "Clean design and works seamlessly with my existing setup.",
            "Top notch quality! You will not regret buying this.",
            "Really glad I bought this. Makes daily tasks so much easier.",
            "Terrible quality. It stopped working after just two days.",
            "Complete waste of money. Cheap plastic and breaks easily.",
            "Very disappointed. Nothing like the pictures or description.",
            "Does not work at all. Arrived damaged and customer support never replied.",
            "Not good. The battery drains in less than an hour.",
            "Awful experience. Loud noise and overheats quickly.",
            "Poorly made and extremely frustrating to assemble.",
            "Would not recommend. Stopped charging after the first week.",
            "Too expensive for such low quality. Returning it immediately.",
            "Horrible product. Glitchy software and keeps disconnecting.",
            "Not worth the price. Very flimsy and feels cheap.",
            "Worst purchase ever. Completely useless right out of the box.",
            "Extremely slow and freezes constantly. Total letdown.",
            "Bad smell out of the package and parts were missing.",
            "Uncomfortable to use and leaves marks everywhere.",
            "Failed within a month. Save your money and buy something else.",
            "Very poor performance. Barely gets the job done.",
            "Broken on arrival and replacement was also defective.",
            "Not happy at all. Hard to use and instructions make no sense.",
            "Regret buying this. Cheaply constructed and unreliable.",
            "Disappointing battery life and weak signal strength.",
            "Does not fit properly and keeps slipping off.",
            "Overpriced junk. Stopped turning on yesterday.",
            "Terrible design. Leaks water every time I use it.",
            "Not satisfied. Scratched easily on the very first day.",
            "Frustratingly bad quality control. Buttons stick constantly.",
            "Annoying buzzing sound and poor build quality.",
            "Absolute garbage. Do not waste your time or money.",
            "Noisy, heavy, and underpowered. Completely dissatisfied.",
            "Very bad customer experience and defective hardware.",
            None,
            "   ",
            "Great product, missing sentiment label",
        ],
        "sentiment": [
            *["Positive"] * 30,
            *["Negative"] * 30,
            "Positive",
            "Negative",
            None,
        ],
    }
    pd.DataFrame(sample_data).to_csv(csv_path, index=False)
    print(f"Created sample dataset at '{csv_path}'.")


# ---------------------------------------------------------------------------
# 2. Clean text and handle missing values
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """Lowercase text and remove URLs, HTML tags, punctuation, and extra spaces."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)      # Remove URLs
    text = re.sub(r"<.*?>", "", text)               # Remove HTML tags
    text = re.sub(r"[^a-z\s]", " ", text)           # Keep only letters and spaces
    text = re.sub(r"\s+", " ", text).strip()        # Collapse multiple spaces
    return text


def load_and_clean_data(csv_path: str) -> pd.DataFrame:
    """Load CSV reviews using Pandas, handle missing values, and clean text."""
    df = pd.read_csv(csv_path)
    print(f"Raw dataset shape: {df.shape}")
    print("Missing values per column:\n", df.isnull().sum(), sep="")

    # Drop rows with missing review or sentiment
    df = df.dropna(subset=["review", "sentiment"]).copy()

    # Standardize sentiment labels and keep only Positive / Negative
    df["sentiment"] = df["sentiment"].astype(str).str.strip().str.capitalize()
    df = df[df["sentiment"].isin(["Positive", "Negative"])].copy()

    # Clean the review text and drop rows that become empty after cleaning
    df["cleaned_review"] = df["review"].apply(clean_text)
    df = df[df["cleaned_review"].str.len() > 0].reset_index(drop=True)

    print(f"\nCleaned dataset shape: {df.shape}")
    print("Class distribution:\n", df["sentiment"].value_counts(), sep="")
    return df


# ---------------------------------------------------------------------------
# 3. Train TF-IDF + Logistic Regression model and evaluate
# ---------------------------------------------------------------------------
def train_and_evaluate(df: pd.DataFrame):
    """Split data, extract TF-IDF features, train Logistic Regression, and evaluate."""
    X = df["cleaned_review"]
    y = df["sentiment"]

    # Split into 80% training and 20% testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Convert text to TF-IDF numerical features.
    # Keeping words like "not" (no stop-word removal) with (1, 2) n-grams
    # helps capture phrases such as "not good" or "not worth".
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # Train Logistic Regression classifier
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_tfidf, y_train)

    # Predict on the test set and evaluate
    y_pred = model.predict(X_test_tfidf)
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, pos_label="Positive")

    print("\n" + "=" * 50)
    print("MODEL EVALUATION METRICS")
    print("=" * 50)
    print(f"Accuracy : {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"F1-score : {f1:.4f}")
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred))

    return vectorizer, model, y_test, y_pred, accuracy, f1


# ---------------------------------------------------------------------------
# 4. Visualize evaluation metrics & confusion matrix with Matplotlib
# ---------------------------------------------------------------------------
def plot_results(y_test, y_pred, accuracy: float, f1: float) -> None:
    """Display evaluation metrics and confusion matrix using Matplotlib."""
    labels = ["Negative", "Positive"]
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Subplot 1: Accuracy and F1-score bar chart
    metric_names = ["Accuracy", "F1-score"]
    metric_values = [accuracy, f1]
    bars = axes[0].bar(metric_names, metric_values, color=["#2b7bba", "#3ca374"], width=0.5)
    axes[0].set_ylim(0, 1.15)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Model Evaluation Metrics")
    for bar, val in zip(bars, metric_values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.03,
            f"{val:.2%}",
            ha="center",
            fontweight="bold",
        )

    # Subplot 2: Confusion Matrix heatmap
    im = axes[1].imshow(cm, interpolation="nearest", cmap="Blues")
    axes[1].set_title("Confusion Matrix")
    axes[1].set_xticks(np.arange(len(labels)))
    axes[1].set_yticks(np.arange(len(labels)))
    axes[1].set_xticklabels(labels)
    axes[1].set_yticklabels(labels)
    axes[1].set_xlabel("Predicted Label")
    axes[1].set_ylabel("True Label")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            axes[1].text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontweight="bold",
                fontsize=12,
            )

    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    plt.tight_layout()
    print("\nDisplaying evaluation charts (close the plot window to continue if running locally)...")
    plt.show()


# ---------------------------------------------------------------------------
# 5. Predict sentiment for new reviews
# ---------------------------------------------------------------------------
def predict_review_sentiment(review_text: str, vectorizer: TfidfVectorizer, model: LogisticRegression):
    """Clean a new review, transform with TF-IDF, and predict Positive/Negative."""
    cleaned = clean_text(review_text)
    if not cleaned:
        return "Unknown (empty text)", 0.0

    features = vectorizer.transform([cleaned])
    prediction = model.predict(features)[0]
    confidence = np.max(model.predict_proba(features))
    return prediction, float(confidence)


def interactive_prediction_loop(vectorizer: TfidfVectorizer, model: LogisticRegression) -> None:
    """Allow the user to enter new reviews and view predicted sentiment."""
    print("\n" + "=" * 50)
    print("PREDICT SENTIMENT ON NEW REVIEWS")
    print("=" * 50)

    sample_reviews = [
        "The product works great and delivery was super fast!",
        "Not good at all, broke after one day and feels cheap.",
    ]
    print("Sample Predictions:")
    for text in sample_reviews:
        label, conf = predict_review_sentiment(text, vectorizer, model)
        print(f"  Review    : {text}")
        print(f"  Sentiment : {label} (confidence: {conf:.2%})\n")

    print("Enter your own product review below (type 'quit' to exit):")
    while True:
        try:
            user_review = input("\nYour review: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting prediction loop.")
            break

        if user_review.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break
        if not user_review:
            print("Please enter a non-empty review.")
            continue

        label, conf = predict_review_sentiment(user_review, vectorizer, model)
        print(f"Predicted Sentiment: {label} (confidence: {conf:.2%})")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    csv_path = os.path.join(base_dir, "product_reviews.csv")
    if not os.path.exists(csv_path):
        create_sample_dataset(csv_path)

    df = load_and_clean_data(csv_path)
    vectorizer, model, y_test, y_pred, accuracy, f1 = train_and_evaluate(df)
    plot_results(y_test, y_pred, accuracy, f1)
    interactive_prediction_loop(vectorizer, model)


if __name__ == "__main__":
    main()