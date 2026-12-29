"""Credit Card Fraud Detection - Streamlit app.  Run: streamlit run app1.py"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="wide")

FOLDER = Path(__file__).parent
DATA_NAMES = ["Credit_Card_Fraud_Detection_Data.xlsx", "Credit Card Fraud Detection Data.xlsx"]
DEFAULT_THRESHOLD = {"Logistic Regression": 0.50, "Decision Tree": 0.50,
                     "Random Forest": 0.15, "KNN": 0.50, "SVM": 0.50}


@st.cache_data
def load_data():
    for name in DATA_NAMES:
        if (FOLDER / name).exists():
            return pd.read_excel(FOLDER / name)
    return None


def fraud_scores(model, X_new):
    """Score from 0 to 1. SVM has no probabilities, so its margin is rescaled."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X_new)[:, 1]
    return 1 / (1 + np.exp(-model.decision_function(X_new)))


@st.cache_resource(show_spinner="Training model...")
def train(model_name):
    """Same preprocessing and split as the project notebook."""
    data = load_data()
    X = data.drop(columns=["is_fraud", "transaction_id"])
    y = data["is_fraud"]
    num_cols = X.select_dtypes(include=np.number).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    classifiers = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM": SVC(kernel="rbf", class_weight="balanced", random_state=42),
    }
    clf = classifiers[model_name]

    model = Pipeline([
        ("preprocessor", ColumnTransformer([
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ])),
        ("classifier", clf),
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)
    model.fit(X_train, y_train)
    return model, y_test, fraud_scores(model, X_test)


def prepare_batch(df, X):
    """Validate an uploaded file and match the training column types."""
    missing = [c for c in X.columns if c not in df.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    out = df[X.columns].copy()
    truth = {"true": True, "1": True, "yes": True, "1.0": True,
             "false": False, "0": False, "no": False, "0.0": False}
    for col in X.columns:
        if pd.api.types.is_bool_dtype(X[col]):
            out[col] = out[col].astype(str).str.strip().str.lower().map(truth)
        elif pd.api.types.is_numeric_dtype(X[col]):
            out[col] = pd.to_numeric(out[col], errors="coerce")
    bad = out.isna().any(axis=1)
    if bad.any():
        raise ValueError(f"{bad.sum()} row(s) have blank or invalid values.")
    for col in X.columns:
        if pd.api.types.is_bool_dtype(X[col]):
            out[col] = out[col].astype(bool)
    return out


data = load_data()
if data is None:
    st.error(f"Dataset not found. Put '{DATA_NAMES[0]}' in the same folder as app1.py.")
    st.stop()
X = data.drop(columns=["is_fraud", "transaction_id"])

st.title("💳 Credit Card Fraud Detection")

fraud_pct = data["is_fraud"].mean() * 100
p1, p2 = st.columns(2)
p1.metric("Fraud transactions in dataset", f"{fraud_pct:.2f}%")
p2.metric("Genuine transactions in dataset", f"{100 - fraud_pct:.2f}%")

with st.sidebar:
    st.header("Settings")
    model_name = st.selectbox("Model", list(DEFAULT_THRESHOLD))
    threshold = st.slider("Fraud alert threshold", 0.01, 0.99,
                          DEFAULT_THRESHOLD[model_name], 0.01, key=f"thr_{model_name}")
    st.caption("Lower catches more fraud but raises more false alarms.")

model, y_test, test_scores = train(model_name)

tab_single, tab_batch, tab_perf, tab_data = st.tabs(
    ["Check a transaction", "Batch prediction", "Model performance", "Data insights"])

# ---------- Single transaction ----------
with tab_single:
    LABELS = {
        "amount_usd": "Amount (USD)",
        "is_foreign_transaction": "Foreign transaction",
        "used_vpn": "VPN used",
        "ip_country_mismatch": "IP country mismatch",
        "cvv_retry_count": "CVV retries",
        "time_of_day_hour": "Hour of day (0-23)",
        "day_of_week": "Day of week (0-6, as coded in data)",
        "is_ai_generated_scam_attempt": "AI-generated scam attempt",
    }
    with st.form("txn"):
        cols = st.columns(3)
        row = {}
        for i, col in enumerate(X.columns):
            label = LABELS.get(col, col.replace("_", " ").capitalize())
            s = X[col]
            with cols[i % 3]:
                if pd.api.types.is_bool_dtype(s):
                    row[col] = st.checkbox(label, value=False)
                elif pd.api.types.is_integer_dtype(s):
                    row[col] = st.number_input(label, min_value=0,
                                               value=int(s.median()), step=1)
                elif pd.api.types.is_float_dtype(s):
                    row[col] = st.number_input(label, min_value=0.0,
                                               value=float(s.median()))
                else:
                    row[col] = st.selectbox(label, sorted(s.unique()))
        submitted = st.form_submit_button("Check for fraud", type="primary")

    if submitted:
        txn = pd.DataFrame([row])[X.columns]
        score = fraud_scores(model, txn)[0]
        if score >= threshold:
            st.error("🚨 Flagged as potential FRAUD - review this transaction.")
        else:
            st.success("✅ Looks legitimate.")
        f, g = st.columns(2)
        f.metric("Fraud score", f"{score:.1%}")
        g.metric("Genuine score", f"{1 - score:.1%}")
        st.caption(f"Alert threshold: {threshold:.0%}. These are model scores, "
                   "not real-world probabilities.")

        st.subheader("All models on this transaction")
        rows = []
        for name, default in DEFAULT_THRESHOLD.items():
            limit = threshold if name == model_name else default
            value = fraud_scores(train(name)[0], txn)[0]
            rows.append({"Model": name, "Fraud score": f"{value:.1%}",
                         "Genuine score": f"{1 - value:.1%}",
                         "Result": "Fraud" if value >= limit else "Genuine"})
        st.dataframe(pd.DataFrame(rows), hide_index=True)

# ---------- Batch ----------
with tab_batch:
    st.write("Upload a CSV or Excel file with the same columns as the training data.")
    st.download_button("Download sample CSV", X.head(20).to_csv(index=False),
                       "sample_transactions.csv", "text/csv")
    file = st.file_uploader("Transactions file", type=["csv", "xlsx"])
    if file is not None:
        try:
            df = pd.read_csv(file) if file.name.lower().endswith(".csv") else pd.read_excel(file)
            if df.empty:
                raise ValueError("The file has no rows.")
            scores = fraud_scores(model, prepare_batch(df, X))
        except Exception as e:
            st.error(f"Could not process the file. {e}")
        else:
            result = df.assign(risk_score=scores.round(4),
                               fraud_flag=(scores >= threshold).astype(int))
            flagged_pct = result["fraud_flag"].mean() * 100
            a, b, c = st.columns(3)
            a.metric("Transactions", len(result))
            b.metric("Flagged as fraud", f"{flagged_pct:.2f}%")
            c.metric("Predicted genuine", f"{100 - flagged_pct:.2f}%")
            st.dataframe(result.sort_values("risk_score", ascending=False).head(1000))
            st.download_button("Download all results", result.to_csv(index=False),
                               "fraud_predictions.csv", "text/csv")

# ---------- Performance ----------
with tab_perf:
    st.subheader("All models compared (test set, default thresholds)")
    comparison = []
    for name, default in DEFAULT_THRESHOLD.items():
        _, truth, scores_n = train(name)
        pred_n = (scores_n >= default).astype(int)
        comparison.append({
            "Model": name,
            "Threshold": default,
            "Frauds caught": int(((pred_n == 1) & (truth == 1)).sum()),
            "False alarms": int(((pred_n == 1) & (truth == 0)).sum()),
            "Precision": round(precision_score(truth, pred_n, zero_division=0), 3),
            "Recall": round(recall_score(truth, pred_n, zero_division=0), 3),
            "F1 score": round(f1_score(truth, pred_n, zero_division=0), 3),
        })
    comparison = pd.DataFrame(comparison)
    st.dataframe(comparison, hide_index=True)
    st.bar_chart(comparison.set_index("Model")[["Precision", "Recall", "F1 score"]],
                 stack=False)

    st.subheader("Selected model")
    pred = (test_scores >= threshold).astype(int)
    st.write(f"{model_name} on the 20% test set ({len(y_test):,} transactions, "
             f"{int(y_test.sum())} fraud), at threshold {threshold:.2f}.")
    m = st.columns(4)
    m[0].metric("Precision", f"{precision_score(y_test, pred, zero_division=0):.1%}")
    m[1].metric("Recall (fraud caught)", f"{recall_score(y_test, pred, zero_division=0):.1%}")
    m[2].metric("F1 score", f"{f1_score(y_test, pred, zero_division=0):.3f}")
    m[3].metric("PR-AUC", f"{average_precision_score(y_test, test_scores):.3f}")
    st.subheader("Confusion matrix")
    st.table(pd.DataFrame(confusion_matrix(y_test, pred, labels=[0, 1]),
                          index=["Actual legitimate", "Actual fraud"],
                          columns=["Predicted legitimate", "Predicted fraud"]))
    st.caption("Accuracy is left out on purpose: with so little fraud, "
               "predicting 'legitimate' every time already scores about 98%.")

# ---------- Data ----------
with tab_data:
    a, b, c = st.columns(3)
    a.metric("Transactions", f"{len(data):,}")
    b.metric("Fraud cases", f"{int(data['is_fraud'].sum()):,}")
    c.metric("Fraud rate", f"{data['is_fraud'].mean():.2%}")
    by = st.selectbox("Fraud rate (%) by",
                      ["merchant_category", "channel", "card_type", "auth_method",
                       "device_type", "time_of_day_hour"])
    st.bar_chart(data.groupby(by)["is_fraud"].mean() * 100)