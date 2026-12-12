# Spam Message Detector

A simple beginner-friendly Python project that detects whether an SMS message is **SPAM** or **HAM (Not Spam)** using Pandas, Scikit-learn (`MultinomialNB`), and Matplotlib.

## Live Demo

- **Web App (Netlify):** https://spammessagedetectorapp.netlify.app

## Dataset Source

- **Dataset:** UCI Machine Learning Repository — SMS Spam Collection
- **Page:** https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- **Archive URL:** https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip
- **Creators:** Tiago A. Almeida & José María Gómez Hidalgo

> The dataset (`data/SMSSpamCollection`) contains 5,572 labeled SMS messages (`ham` and `spam`). If `data/SMSSpamCollection` is missing, `spam_detector.py` downloads and extracts it automatically.

## Setup Steps

1. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the detector:**
   ```bash
   python spam_detector.py
   ```
   *(Pass `--no-show` if you only want to save the confusion matrix plot without opening a window.)*

4. **Test with your own messages:**
   Type any message at the `Enter message:` prompt to see whether it is predicted as `SPAM` or `HAM (Not Spam)` along with confidence. Type `quit` or `exit` to stop.

## Project Files

- `spam_detector.py` — Loads & cleans data, trains Naive Bayes, prints metrics, plots the confusion matrix, and runs the interactive prompt.
- `requirements.txt` — Python dependencies (`pandas`, `scikit-learn`, `matplotlib`).
- `.gitignore` — Excludes cache files, virtual environments, secrets (`.env`, keys), and downloaded zip archives.
- `data/SMSSpamCollection` — UCI SMS Spam Collection dataset.
- `outputs/confusion_matrix.png` — Saved confusion matrix plot.
- `outputs/result_screenshot.png` — Sample run output and confusion matrix screenshot.

## Results

Running on the cleaned dataset (5,157 unique messages: 4,515 `ham`, 642 `spam`) with an 80/20 stratified train/test split:

- **Accuracy:** `98.55%`
- **Precision:** `97.48%`
- **Recall:** `90.62%`

![Spam Message Detector Result](outputs/result_screenshot.png)
