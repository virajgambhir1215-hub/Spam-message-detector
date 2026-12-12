"""Spam Message Detector using Pandas, Scikit-learn (Naive Bayes), and Matplotlib."""

import argparse
from pathlib import Path
import re
import urllib.request
import zipfile

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATASET_PATH = DATA_DIR / "SMSSpamCollection"
PLOT_PATH = BASE_DIR / "outputs" / "confusion_matrix.png"


def ensure_dataset(dataset_path: Path = DATASET_PATH) -> Path:
    """Download and extract the UCI SMS Spam Collection dataset if missing."""
    if dataset_path.exists():
        return dataset_path

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_DIR / "sms_spam_collection.zip"
    print(f"Downloading dataset from {DATA_URL} ...")
    urllib.request.urlretrieve(DATA_URL, zip_path)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DATA_DIR)
    zip_path.unlink(missing_ok=True)
    return dataset_path


def clean_text(text: str) -> str:
    """Lowercase text and collapse extra whitespace."""
    text = str(text).lower().strip()
    return re.sub(r"\s+", " ", text)


def load_and_clean_data(dataset_path: Path) -> pd.DataFrame:
    """Load the tab-separated SMS dataset with Pandas and clean it."""
    df = pd.read_csv(
        dataset_path,
        sep="\t",
        header=None,
        names=["label", "message"],
        encoding="utf-8",
    )

    raw_count = len(df)
    # Drop missing rows and exact duplicate messages
    df = df.dropna(subset=["label", "message"]).copy()
    df["message"] = df["message"].apply(clean_text)
    df = df[df["message"] != ""].drop_duplicates(subset=["label", "message"])

    # Convert labels to numbers: ham -> 0, spam -> 1
    df["target"] = df["label"].map({"ham": 0, "spam": 1})
    df = df.dropna(subset=["target"]).reset_index(drop=True)
    df["target"] = df["target"].astype(int)

    print(f"Loaded {raw_count} messages -> {len(df)} unique cleaned messages")
    print(f"Class counts: ham={int((df['target'] == 0).sum())}, spam={int((df['target'] == 1).sum())}")
    return df


def train_and_evaluate(df: pd.DataFrame):
    """Split data, train a Naive Bayes classifier, and return model + test metrics."""
    X_train, X_test, y_train, y_test = train_test_split(
        df["message"],
        df["target"],
        test_size=0.2,
        random_state=42,
        stratify=df["target"],
    )

    # Convert SMS text into word-count features
    vectorizer = CountVectorizer(stop_words="english")
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Train Multinomial Naive Bayes model
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)

    # Evaluate on the held-out test set
    y_pred = model.predict(X_test_vec)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "cm": confusion_matrix(y_test, y_pred),
    }

    print("\n--- Model Evaluation (Test Set) ---")
    print(f"Accuracy : {metrics['accuracy']:.4f} ({metrics['accuracy'] * 100:.2f}%)")
    print(f"Precision: {metrics['precision']:.4f} ({metrics['precision'] * 100:.2f}%)")
    print(f"Recall   : {metrics['recall']:.4f} ({metrics['recall'] * 100:.2f}%)")
    return vectorizer, model, metrics


def save_confusion_matrix_plot(cm, output_path: Path = PLOT_PATH, show_plot: bool = True) -> None:
    """Save (and optionally display) the confusion matrix plot."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Ham (Not Spam)", "Spam"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("SMS Spam Detector - Confusion Matrix")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    print(f"\nSaved confusion matrix plot to: {output_path}")

    if show_plot:
        plt.show(block=False)
        plt.pause(0.1)
    else:
        plt.close(fig)


def predict_message(text: str, vectorizer: CountVectorizer, model: MultinomialNB) -> tuple[str, float]:
    """Predict whether a single message is SPAM or HAM along with confidence."""
    cleaned = clean_text(text)
    features = vectorizer.transform([cleaned])
    pred = int(model.predict(features)[0])
    probs = model.predict_proba(features)[0]
    label = "SPAM" if pred == 1 else "HAM (Not Spam)"
    confidence = float(probs[pred]) * 100
    return label, confidence


def interactive_loop(vectorizer: CountVectorizer, model: MultinomialNB) -> None:
    """Let the user type messages and see live spam predictions."""
    print("\n--- Interactive Spam Checker ---")
    print("Type a message below to check it (type 'quit' or 'exit' to stop).\n")

    while True:
        try:
            user_msg = input("Enter message: ").strip()
        except EOFError:
            break

        if not user_msg:
            continue
        if user_msg.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break

        label, confidence = predict_message(user_msg, vectorizer, model)
        print(f"Prediction: {label} ({confidence:.2f}% confidence)\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Beginner SMS Spam Message Detector")
    parser.add_argument("--no-show", action="store_true", help="Save plot without opening a window")
    args = parser.parse_args()

    dataset_path = ensure_dataset()
    df = load_and_clean_data(dataset_path)
    vectorizer, model, metrics = train_and_evaluate(df)
    save_confusion_matrix_plot(metrics["cm"], show_plot=not args.no_show)
    interactive_loop(vectorizer, model)


if __name__ == "__main__":
    main()
