"""
CLASSIFLIX  -  a Netflix-style app that teaches a computer to sort text into groups.

What it does, in plain words:
  1. You upload a table (CSV / Excel / JSON) that has some text and a "label" column.
  2. The app learns from the examples (this is called "training a model").
  3. You can then type new text and the app predicts which label it belongs to.

Example: tickets with a "priority" column  ->  predict the priority of a new ticket.

How to run:
    pip install -r requirements.txt
    streamlit run app.py
"""

import csv
import hashlib
import io
import time
import warnings
from html import escape

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

# ============================================================
# SETTINGS  (safe to change)
# ============================================================
TEST_SIZE = 0.20          # 20% of the rows are hidden during training and used to grade the models
MAX_ROWS = 50_000         # use at most this many rows (keeps the app fast)
MAX_CLASSES = 30          # keep the 30 most common labels, group the rest as "Other"
VOCAB_SIZE = 5_000        # how many different words/phrases the model may look at
FILE_TYPES = ["csv", "tsv", "txt", "xlsx", "xls", "json"]
ALL_MODELS = ["Logistic Regression", "Linear SVM", "Naive Bayes", "Random Forest"]
DEFAULT_MODELS = ["Logistic Regression", "Linear SVM", "Naive Bayes"]  # Random Forest is slower
RED = "#E50914"           # Netflix red

# Words in a column name that suggest it is the label we want to predict
LABEL_HINTS = ["priority", "label", "target", "category", "class", "sentiment",
               "severity", "urgency", "status", "department", "queue", "tag", "type"]

# ============================================================
# FORCE DARK THEME (creates .streamlit/config.toml once if it is missing)
# After the very first run, stop the app (Ctrl+C) and start it again.
# ============================================================
from pathlib import Path

DARK_THEME = """[theme]
base = "dark"
primaryColor = "#E50914"
backgroundColor = "#141414"
secondaryBackgroundColor = "#1f1f1f"
textColor = "#FFFFFF"
"""
try:
    _config_file = Path(".streamlit") / "config.toml"
    if not _config_file.exists():
        _config_file.parent.mkdir(exist_ok=True)
        _config_file.write_text(DARK_THEME)
except OSError:
    pass  # read-only folder: the CSS below still darkens most things

# ============================================================
# PAGE LOOK (Netflix theme)
# ============================================================
st.set_page_config(page_title="Classiflix", page_icon="🎬", layout="wide")

st.markdown(
    """
<style>
/* ---------- page + sidebar ---------- */
html, body, .stApp, [data-testid="stAppViewContainer"] { background: #141414; color: #ffffff; }
.stApp { background: linear-gradient(180deg, #000000 0%, #141414 320px); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] *, [data-testid="stHeader"] * { color: #ffffff; }
[data-testid="stSidebar"], [data-testid="stSidebar"] > div { background: #0b0b0b; border-right: 1px solid #262626; }
hr { border-color: #2a2a2a; }

/* ---------- text ---------- */
.stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stMarkdownContainer"] *,
.stApp [data-testid="stWidgetLabel"] *, .stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stMetricLabel"] *, .stApp [data-testid="stMetricValue"],
.stApp [data-testid="stCheckbox"] *, .stApp [data-testid="stRadio"] *,
.stApp [data-testid="stExpander"] summary *, .stApp [data-testid="stAlert"] * { color: #ffffff; }

/* ---------- inputs, dropdowns, tags ---------- */
[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="textarea"],
.stTextArea textarea, .stTextInput input, .stNumberInput input {
    background: #222222 !important; color: #ffffff !important; border-color: #444444 !important; }
[data-baseweb="select"] *, [data-baseweb="input"] * { color: #ffffff !important; }
[data-baseweb="select"] svg { fill: #ffffff !important; }
[data-baseweb="tag"] { background: #E50914 !important; }
[data-baseweb="popover"], [data-baseweb="popover"] > div, [data-baseweb="popover"] ul,
[data-baseweb="menu"] { background: #222222 !important; }
[role="option"], [data-baseweb="popover"] li, [data-baseweb="menu"] li {
    background: #222222 !important; color: #ffffff !important; }
[role="option"]:hover, [role="option"][aria-selected="true"] { background: #E50914 !important; }

/* ---------- checkbox ---------- */
[data-baseweb="checkbox"] > span:first-child { background: #222222 !important; border: 2px solid #777777 !important; }
[data-baseweb="checkbox"]:has(input:checked) > span:first-child {
    background: #E50914 !important; border-color: #E50914 !important; }

/* ---------- file upload ---------- */
[data-testid="stFileUploaderDropzone"] { background: #1f1f1f !important; border: 1px dashed #555555; }
[data-testid="stFileUploaderDropzone"] * { color: #ffffff !important; }
[data-testid="stFileUploaderFile"], [data-testid="stFileUploaderFile"] * { background: #2a2a2a; color: #ffffff !important; }
[data-testid="stFileUploaderDropzone"] button { background: #E50914 !important; color: #ffffff !important; border: 0; }

/* ---------- navigation (radio) as Netflix pills ---------- */
[data-testid="stRadio"] [role="radiogroup"] { gap: 10px; }
[data-testid="stRadio"] label { background: #1f1f1f; border: 1px solid #333333; border-radius: 20px;
                                padding: 6px 16px; cursor: pointer; }
[data-testid="stRadio"] label:hover { border-color: #E50914; }
[data-testid="stRadio"] label:has(input:checked) { background: #E50914; border-color: #E50914; }
[data-testid="stRadio"] label > div:first-child { display: none; }   /* hide the round radio dot */

/* ---------- boxes: forms, expanders, alerts, metrics ---------- */
[data-testid="stForm"] { background: #141414; border: 1px solid #2a2a2a; border-radius: 8px; }
[data-testid="stExpander"] { background: #1f1f1f; border: 1px solid #333333; border-radius: 6px; }
[data-testid="stAlert"] { background: #1f1f1f; border-left: 4px solid #E50914; border-radius: 6px; }
[data-testid="stMetric"] { background: #1f1f1f; border-left: 4px solid #E50914; padding: 14px 16px; border-radius: 6px; }
.stProgress > div > div > div > div { background: #E50914; }

/* ---------- buttons ---------- */
.stButton > button, [data-testid="stFormSubmitButton"] button {
    background: #E50914; color: #ffffff !important; border: 0; border-radius: 4px; font-weight: 700; }
.stButton > button:hover, [data-testid="stFormSubmitButton"] button:hover { background: #f6121d; }

/* ---------- dark tables (used by show_table) ---------- */
.nf-wrap { overflow-x: auto; border: 1px solid #2a2a2a; border-radius: 6px; margin-bottom: 1rem; }
.nf-table { border-collapse: collapse; width: 100%; font-size: .9rem; background: #141414; color: #ffffff; }
.nf-table th { background: #1f1f1f; color: #E50914 !important; text-align: left !important; padding: 8px 12px;
               border-bottom: 2px solid #E50914; white-space: nowrap; }
.nf-table td { padding: 7px 12px; border-bottom: 1px solid #262626; max-width: 420px; overflow-wrap: anywhere; color: #ffffff !important; }
.nf-table tr:hover td { background: #1f1f1f; }

/* ---------- dark scrollbars ---------- */
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-track { background: #141414; }
::-webkit-scrollbar-thumb { background: #3a3a3a; border-radius: 6px; }
::-webkit-scrollbar-thumb:hover { background: #E50914; }

/* ---------- Netflix branding ---------- */
h1, h2, h3 { letter-spacing: 1.5px; }
h2 { border-left: 5px solid #E50914; padding-left: 12px; }
.brand { font-family: Impact, 'Arial Black', sans-serif; font-size: 3.4rem; color: #E50914 !important;
         letter-spacing: 5px; line-height: 1; text-shadow: 0 2px 14px rgba(229,9,20,.5); }
.tagline { color: #b3b3b3 !important; margin: 2px 0 14px 0; }
.poster { background: linear-gradient(135deg, #E50914, #6b0208); border-radius: 8px; padding: 20px 28px; margin: 12px 0; }
.poster small { letter-spacing: 3px; opacity: .85; }
.poster .big { font-family: Impact, 'Arial Black', sans-serif; font-size: 3.2rem; line-height: 1.1; }
.pick { background: #1f1f1f; border: 1px solid #333333; border-left: 5px solid #E50914;
        border-radius: 6px; padding: 14px 18px; margin: 8px 0 16px; }
.pill { background: #E50914; border-radius: 3px; padding: 2px 8px; font-size: .72rem; font-weight: 700; }
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="brand">CLASSIFLIX</div>'
    '<div class="tagline">Any dataset. Any label. Train, compare and predict in minutes.</div>',
    unsafe_allow_html=True,
)


def show_table(table):
    """Show a table in dark Netflix style (plain HTML, so it is never white)."""
    html = table.to_html(classes="nf-table", border=0, escape=True)
    html = " ".join(line.strip() for line in html.splitlines() if line.strip())  # no blank lines
    html = html.replace("$", "&#36;")  # stop Streamlit treating $...$ as maths
    st.markdown(f'<div class="nf-wrap">{html}</div>', unsafe_allow_html=True)


# ============================================================
# STEP 1: GET THE DATA
# ============================================================
def make_demo_data(rows=800):
    """A small built-in dataset so the app always has something to show."""
    rng = np.random.default_rng(42)
    examples = {
        "Critical": ["Production server is down and no customer can log in",
                     "Payment gateway is failing and every transaction is declined",
                     "Suspected data breach, unauthorized access detected"],
        "High":     ["I was charged twice and need a refund urgently",
                     "Cannot access my account, password reset email never arrives",
                     "The mobile app crashes every time I open checkout"],
        "Medium":   ["The export to PDF feature produces a blank file sometimes",
                     "Notifications are delayed by several minutes",
                     "I would like to change the email address on my account"],
        "Low":      ["How do I change the theme colors in settings?",
                     "Feature request: please add a dark mode",
                     "Question about where to find the user manual"],
    }
    endings = ["", " Please help.", " This is affecting my work.", " Need an update soon."]
    labels = list(examples)
    table = []
    for _ in range(rows):
        label = labels[rng.choice(len(labels), p=[0.1, 0.25, 0.4, 0.25])]
        text = examples[label][rng.integers(3)] + endings[rng.integers(len(endings))]
        table.append((text, label))
    return pd.DataFrame(table, columns=["ticket_text", "priority"])


@st.cache_resource(show_spinner="Reading your file...")
def read_file(raw_bytes: bytes, file_name: str) -> pd.DataFrame:
    """Read CSV / TSV / Excel / JSON into a table. Handles odd encodings and separators."""
    name = file_name.lower()

    if name.endswith((".xlsx", ".xls")):
        table = pd.read_excel(io.BytesIO(raw_bytes))

    elif name.endswith(".json"):
        try:
            table = pd.read_json(io.BytesIO(raw_bytes))
        except ValueError:  # one JSON object per line
            table = pd.read_json(io.BytesIO(raw_bytes), lines=True)

    else:  # csv, tsv, txt
        table, last_error = None, None
        for encoding in ("utf-8-sig", "latin-1"):  # try the common text encodings
            try:
                table = pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding,
                                    on_bad_lines="skip", low_memory=False)
                if table.shape[1] == 1:  # maybe the separator is ; or tab or |
                    sample = raw_bytes[:20000].decode(encoding, errors="ignore")
                    try:
                        sep = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
                        table = pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding, sep=sep,
                                            engine="python", on_bad_lines="skip")
                    except csv.Error:
                        pass  # it really is a single column
                break
            except Exception as error:  # noqa: BLE001
                last_error = error
        if table is None:
            raise last_error

    # Tidy up: drop empty rows/columns and make column names unique text
    table = table.dropna(how="all").dropna(axis=1, how="all")
    names, seen = [], {}
    for col in table.columns:
        col = str(col).strip() or "unnamed"
        seen[col] = seen.get(col, 0) + 1
        names.append(col if seen[col] == 1 else f"{col}_{seen[col] - 1}")
    table.columns = names
    return table.reset_index(drop=True)


def guess_label_column(table):
    """Pick the most likely 'label' column."""
    columns = list(table.columns)
    for hint in LABEL_HINTS:
        for col in columns:
            if hint in col.lower():
                return col
    # Otherwise: the column with the fewest (but at least 2) different values
    best_col, best_count = columns[-1], None
    for col in columns:
        count = table[col].nunique(dropna=True)
        if 2 <= count <= 50 and (best_count is None or count < best_count):
            best_col, best_count = col, count
    return best_col


def guess_text_columns(table, label_col):
    """Pick the column(s) that contain long, mostly-different text."""
    candidates = []
    for col in table.columns:
        if col == label_col or pd.api.types.is_numeric_dtype(table[col]):
            continue
        sample = table[col].dropna().astype(str).head(2000)
        if sample.empty:
            continue
        average_length = sample.str.len().mean()
        mostly_unique = sample.nunique() / len(sample) > 0.3
        if average_length >= 15 and mostly_unique:
            candidates.append((average_length, col))
    candidates.sort(reverse=True)
    picks = [col for _, col in candidates[:2]]
    if not picks:  # nothing looks like text: just use the other columns
        picks = [col for col in table.columns if col != label_col][:3]
    return picks


def join_text_columns(table, columns):
    """Combine several columns into one piece of text per row."""
    text = table[columns[0]].fillna("").astype(str)
    for col in columns[1:]:
        text = text + " " + table[col].fillna("").astype(str)
    return text.str.strip()


# ============================================================
# STEP 2: CLEAN THE DATA
# ============================================================
@st.cache_resource(show_spinner="Preparing data...")
def clean_data(_table, settings):
    """
    Returns (clean_table, notes).
    clean_table has two columns: "text" and "label".
    notes is a list of messages telling the user what we changed.
    (_table starts with "_" so Streamlit does not try to hash it; `settings` identifies it.)
    """
    _, text_columns, label_col = settings
    notes = []

    rows = _table[list(text_columns) + [label_col]].dropna(subset=[label_col])
    label = rows[label_col]

    # A numeric label with many different values (like a score) becomes Low / Medium / High
    if pd.api.types.is_numeric_dtype(label) and label.nunique() > 20:
        try:
            label = pd.qcut(label, q=3, labels=["Low", "Medium", "High"]).astype(str)
        except ValueError:  # too many repeated values to make 3 equal groups
            label = pd.qcut(label, q=3, duplicates="drop").astype(str)
        notes.append(f"'{label_col}' is a number, so it was grouped into Low / Medium / High.")
    else:
        label = label.astype(str).str.strip()

    clean = pd.DataFrame({"text": join_text_columns(rows, list(text_columns)), "label": label})

    before = len(clean)
    clean = clean[(clean["text"] != "") & (~clean["label"].isin(["", "nan", "None"]))]
    if before - len(clean) > 0:
        notes.append(f"Removed {before - len(clean):,} rows with empty text or label.")

    counts = clean["label"].value_counts()
    if len(counts) > MAX_CLASSES:
        clean["label"] = clean["label"].where(clean["label"].isin(counts.index[:MAX_CLASSES]), "Other")
        notes.append(f"Found {len(counts)} labels. Kept the {MAX_CLASSES} most common; the rest are 'Other'.")

    if len(clean) > MAX_ROWS:
        clean = clean.sample(MAX_ROWS, random_state=42)
        notes.append(f"Used a random sample of {MAX_ROWS:,} rows to stay fast.")

    counts = clean["label"].value_counts()
    too_rare = counts[counts < 2].index  # a label with a single example cannot be learned
    if len(too_rare) > 0:
        clean = clean[~clean["label"].isin(too_rare)]
        notes.append(f"Dropped {len(too_rare)} label(s) that have only 1 example.")

    if clean["label"].nunique() < 2 or len(clean) < 10:
        return None, ["Not enough usable data. The app needs at least 10 rows and 2 different labels. "
                      "Try choosing a different label column in the sidebar."]
    return clean.reset_index(drop=True), notes


# ============================================================
# STEP 3: TURN TEXT INTO NUMBERS AND TRAIN MODELS
# ============================================================
@st.cache_resource(show_spinner="Turning text into numbers...")
def make_features(_clean, settings):
    """Split into train/test and convert text to numbers (TF-IDF)."""
    texts, labels = _clean["text"], _clean["label"]

    try:  # stratify = keep the same label mix in train and test
        x_train, x_test, y_train, y_test = train_test_split(
            texts, labels, test_size=TEST_SIZE, random_state=42, stratify=labels)
    except ValueError:  # happens with very small or very many-class data
        x_train, x_test, y_train, y_test = train_test_split(
            texts, labels, test_size=TEST_SIZE, random_state=42)

    if y_train.nunique() < 2:
        return {"error": "The training data has only one label. Use more data or another label column."}

    # Try the best settings first, then simpler ones if the text is unusual
    # (for example other languages, or very short text).
    attempts = [
        dict(stop_words="english", min_df=2, ngram_range=(1, 2)),
        dict(min_df=1, ngram_range=(1, 2)),
        dict(min_df=1, token_pattern=r"(?u)\b\w+\b"),
        dict(analyzer="char_wb", min_df=1, ngram_range=(2, 4)),
    ]
    for options in attempts:
        try:
            vectorizer = TfidfVectorizer(max_features=VOCAB_SIZE, sublinear_tf=True, **options)
            train_numbers = vectorizer.fit_transform(x_train)
            break
        except ValueError:
            continue
    else:
        return {"error": "No usable words were found in the selected input columns."}

    # How many test texts also appear (word for word) in the training data?
    # A high number means the scores below look better than they really are.
    overlap = float(x_test.isin(set(x_train)).mean())

    return {"vectorizer": vectorizer, "x_train": train_numbers,
            "x_test": vectorizer.transform(x_test), "y_train": y_train, "y_test": y_test,
            "overlap": overlap}


def new_model(name):
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=300, class_weight="balanced")
    if name == "Linear SVM":
        return LinearSVC(class_weight="balanced", max_iter=3000)
    if name == "Naive Bayes":
        return ComplementNB()
    return RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42,
                                  class_weight="balanced_subsample")


@st.cache_resource(show_spinner=False)
def train_model(_features, settings, name):
    """Train one model. Returns (model, test_predictions, seconds_taken)."""
    start = time.time()
    model = new_model(name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # hide harmless "did not converge" messages
        model.fit(_features["x_train"], _features["y_train"])
    return model, model.predict(_features["x_test"]), time.time() - start


def get_confidence(model, numbers):
    """How sure is the model about each label? (values add up to 1)"""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(numbers)[0]
    scores = np.atleast_2d(model.decision_function(numbers))  # Linear SVM has no probabilities
    if scores.shape[1] == 1:  # only 2 labels
        scores = np.hstack([-scores, scores])
    exp = np.exp(scores - scores.max(axis=1, keepdims=True))
    return (exp / exp.sum(axis=1, keepdims=True))[0]


# ============================================================
# SIDEBAR: CHOOSE DATA AND SETTINGS
# ============================================================
st.sidebar.markdown("### 📁 Your data")
uploaded = st.sidebar.file_uploader("Upload CSV / TSV / Excel / JSON", type=FILE_TYPES)
use_demo = st.sidebar.checkbox("Use the built-in demo data", value=uploaded is None)

table, data_id, source_name = None, "demo", "Built-in demo data"
if uploaded is not None and not use_demo:
    try:
        raw = uploaded.getvalue()
        table = read_file(raw, uploaded.name)
        if table.shape[1] < 2 or table.empty:
            raise ValueError("the file needs at least 2 columns and 1 row")
        data_id, source_name = hashlib.md5(raw, usedforsecurity=False).hexdigest()[:12], uploaded.name
    except Exception as error:  # noqa: BLE001
        st.sidebar.error(f"Could not use '{uploaded.name}': {error}. Showing demo data instead.")
        table = None
if table is None:
    table = make_demo_data()
    data_id, source_name = "demo", "Built-in demo data"

all_columns = table.columns.tolist()
suggested_label = guess_label_column(table)
suggested_text = guess_text_columns(table, suggested_label)

with st.sidebar.form("settings_form"):
    st.markdown("### ⚙️ Settings")
    label_col = st.selectbox("🎯 Label column (what to predict)", all_columns,
                             index=all_columns.index(suggested_label), key=f"label_{data_id}")
    text_columns = st.multiselect("📝 Input column(s) (the text to learn from)", all_columns,
                                  default=suggested_text, key=f"text_{data_id}")
    chosen_models = st.multiselect("🤖 Models", ALL_MODELS, default=DEFAULT_MODELS)
    st.form_submit_button("▶ Apply & train")

text_columns = [col for col in text_columns if col != label_col]  # label can't also be an input
if not text_columns:
    st.warning("Choose at least one input column (different from the label) in the sidebar.")
    st.stop()
if not chosen_models:
    st.warning("Choose at least one model in the sidebar.")
    st.stop()

# `settings` identifies this exact combination of data + choices (used for caching)
settings = (data_id, tuple(text_columns), label_col)

clean, notes = clean_data(table, settings)
if clean is None:
    st.error(notes[0])
    st.stop()


def get_trained_models():
    """Convert text and train the chosen models (results are cached, so this is fast next time)."""
    features = make_features(clean, settings)
    if "error" in features:
        st.error(features["error"])
        st.stop()

    if "Random Forest" in chosen_models and len(clean) > 20000:
        st.warning("Random Forest is slow on big data. Un-select it in the sidebar for faster results.")

    models = {}
    progress = st.progress(0.0, text="Training models...")
    for i, name in enumerate(chosen_models):
        try:
            models[name] = train_model(features, settings, name)
        except Exception as error:  # noqa: BLE001
            st.warning(f"{name} was skipped: {error}")
        progress.progress((i + 1) / len(chosen_models), text=f"Finished {name}")
    progress.empty()

    if not models:
        st.error("No model could be trained on this data.")
        st.stop()
    return features, models


# ============================================================
# NAVIGATION
# ============================================================
page = st.radio("Go to", ["🏠 Overview", "📈 Performance", "🔮 Predict"],
                horizontal=True, label_visibility="collapsed")
st.markdown("---")

# ============================================================
# PAGE 1: OVERVIEW
# ============================================================
if page == "🏠 Overview":
    st.header("Your dataset")
    st.caption(f"Source: {source_name}")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows in file", f"{len(table):,}")
    col2.metric("Rows used", f"{len(clean):,}")
    col3.metric("Labels", clean["label"].nunique())
    col4.metric("Input columns", len(text_columns))

    for note in notes:
        st.info(note)

    st.subheader("Preview")
    show_table(table.head(10))

    st.subheader("How many examples per label?")
    st.bar_chart(clean["label"].value_counts(), color=RED)

    with st.expander("ℹ️ How does this app work?"):
        st.markdown(
            "1. **Upload** a table in the sidebar, or use the demo data.\n"
            "2. Choose the **label column** (what you want to predict) and the **input column(s)** (the text).\n"
            "3. Open **Performance** to see how well each model learned. 100% means perfect, 0% means useless.\n"
            "4. Open **Predict**, type some text and see which label the model chooses."
        )

# ============================================================
# PAGE 2: PERFORMANCE
# ============================================================
elif page == "📈 Performance":
    st.header("Model showdown")
    features, models = get_trained_models()
    y_test = features["y_test"]

    if features["overlap"] > 0.5:
        st.warning(
            f"{features['overlap']:.0%} of the test rows also appear word-for-word in the training rows "
            "(duplicates). The scores below are probably too good to be true. "
            "Remove duplicate rows or use more varied data to get a realistic result."
        )

    # Grade each model on the rows it has never seen
    scoreboard = []
    for name, (_, predictions, seconds) in models.items():
        scoreboard.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, predictions), 4),
            "Precision": round(precision_score(y_test, predictions, average="weighted", zero_division=0), 4),
            "Recall": round(recall_score(y_test, predictions, average="weighted", zero_division=0), 4),
            "F1 Score": round(f1_score(y_test, predictions, average="weighted", zero_division=0), 4),
            "Seconds to train": round(seconds, 2),
        })
    scoreboard = pd.DataFrame(scoreboard).sort_values("F1 Score", ascending=False).reset_index(drop=True)

    best = scoreboard.iloc[0]
    st.markdown(
        f'<div class="pick"><span class="pill">TOP PICK</span> &nbsp;<b>{escape(str(best["Model"]))}</b>'
        f' &nbsp;·&nbsp; F1 {best["F1 Score"]:.3f} &nbsp;·&nbsp; Accuracy {best["Accuracy"]:.3f}</div>',
        unsafe_allow_html=True,
    )
    show_table(scoreboard)
    st.bar_chart(scoreboard.set_index("Model")[["Accuracy", "Precision", "Recall", "F1 Score"]],
                 color=["#E50914", "#B20710", "#831010", "#564d4d"])

    st.subheader("Look closer at one model")
    names = list(models.keys())
    chosen = st.selectbox("Model", names, index=names.index(best["Model"]))
    predictions = models[chosen][1]

    st.caption("Per-label scores")
    report = classification_report(y_test, predictions, zero_division=0, output_dict=True)
    report.pop("accuracy", None)
    show_table(pd.DataFrame(report).T.round(3))

    st.caption("Confusion matrix: rows = real label, columns = what the model predicted")
    top_labels = [str(label) for label in y_test.value_counts().index[:15]]
    matrix = confusion_matrix(y_test.astype(str), pd.Series(predictions).astype(str), labels=top_labels)
    show_table(pd.DataFrame(matrix, index=top_labels, columns=top_labels))
    if y_test.nunique() > 15:
        st.caption("Only the 15 most common labels are shown.")

# ============================================================
# PAGE 3: PREDICT
# ============================================================
else:
    st.header(f"Predict: {label_col}")
    features, models = get_trained_models()

    with st.form("predict_form"):
        model_name = st.selectbox("Model", list(models.keys()))
        user_text = st.text_area("Type or paste some text", height=140,
                                 placeholder="Example: My account is locked and I cannot reset my password")
        go = st.form_submit_button("▶ Predict")

    if go:
        if not user_text.strip():
            st.warning("Please type some text first.")
        else:
            model = models[model_name][0]
            numbers = features["vectorizer"].transform([user_text.strip()])
            confidence = pd.DataFrame({"Label": model.classes_.astype(str),
                                       "Confidence": get_confidence(model, numbers)})
            # Save the answer so it stays visible if the page refreshes
            st.session_state["prediction"] = {
                "settings": settings,
                "model": model_name,
                "answer": str(model.predict(numbers)[0]),
                "confidence": confidence.sort_values("Confidence", ascending=False).head(10),
            }

    saved = st.session_state.get("prediction")
    if saved and saved["settings"] == settings:
        st.markdown(
            f'<div class="poster"><small>PREDICTED {escape(label_col.upper())}</small>'
            f'<div class="big">{escape(saved["answer"])}</div></div>',
            unsafe_allow_html=True,
        )
        st.caption(f"Model used: {saved['model']}. Chart shows how sure the model is about each label.")
        st.bar_chart(saved["confidence"].set_index("Label"), color=RED)
