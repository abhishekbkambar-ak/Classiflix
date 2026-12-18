# 🎬 Classiflix
🔗 **Live demo:** https://classiflix-abhishek.streamlit.app

![Classiflix screenshot](screenshot.png)

A Netflix-style web app that teaches a computer to **sort text into groups**.
Upload a table with a text column and a label column, compare several machine-learning
models, and predict the label of new text — all in the browser, no coding needed.

> Example: support tickets with a `priority` column → predict the priority of a new ticket.

## Features
- Upload **CSV, TSV, TXT, Excel (.xlsx/.xls) or JSON** (auto-detects encoding and separator)
- Auto-guesses the label column and text column(s); you can change them
- Trains and compares **Logistic Regression, Linear SVM, Naive Bayes, Random Forest**
- Shows Accuracy, Precision, Recall, F1, training time, per-label scores and a confusion matrix
- Live prediction with a confidence chart
- Built-in demo data so it works out of the box

## Quick start
```bash
git clone https://github.com/abhishekbkambar-ak/Classiflix.git
cd Classiflix
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Open http://localhost:8501. Try `sample_data/sample_messages.csv` (label column: `category`).

## How it works
1. **Clean** – drops empty rows, keeps the 30 most common labels (rest → "Other"), caps at 50,000 rows.
2. **Vectorize** – TF-IDF turns text into numbers (up to 5,000 words/phrases).
3. **Train** – 80% of rows train the model; 20% are hidden and used to grade it.
4. **Predict** – the chosen model labels new text and shows its confidence.

Settings (test size, max rows, vocabulary size…) are at the top of `app.py`.

## Reading the results
| Metric | Meaning |
|---|---|
| Accuracy | % of test rows labelled correctly |
| Precision / Recall | how trustworthy / how complete predictions are (weighted by label size) |
| F1 | balance of precision and recall — used to pick the "Top pick" |

Very high scores (≈100%) on your own data usually mean **duplicate rows** or a text column that
leaks the answer — check for that before trusting the model. The built-in demo data is highly
repetitive on purpose, so its 100% score is not a real-world benchmark.

## Project structure
```
classiflix/
├── app.py                  # the whole application
├── requirements.txt        # runtime dependencies
├── requirements-dev.txt    # + pytest
├── sample_data/            # example dataset
├── tests/test_app.py       # smoke tests
├── .streamlit/config.toml  # dark theme
└── .github/workflows/ci.yml
```

## Run the tests
```bash
pip install -r requirements-dev.txt
pytest
```

## Deploy free
Push to GitHub → go to [share.streamlit.io](https://share.streamlit.io) → pick the repo → main file `app.py`.

## Limitations
- Models live in memory only (not saved to disk) and retrain when you change settings.
- Text only; no deep-learning models. Best for short/medium English text (falls back to character n-grams for other languages).

## License
MIT — see [LICENSE](LICENSE).
