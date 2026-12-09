"""Train, save, load and use the Random Forest classifier."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from .data_generator import load_training_data, to_feature_frame
from .features import FEATURES, extract_features

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "dns_model.joblib"


def train_and_save():
    raw = load_training_data()
    X = to_feature_frame(raw)[FEATURES]
    y = raw["label"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(n_estimators=150, random_state=42)
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    metrics = {
        "accuracy": float(accuracy_score(y_te, pred)),
        "report": classification_report(y_te, pred, target_names=["Normal", "Suspicious"]),
        "cm": confusion_matrix(y_te, pred).tolist(),
    }
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "metrics": metrics}, MODEL_PATH)
    return model, metrics


def load_or_train():
    if MODEL_PATH.exists():
        bundle = joblib.load(MODEL_PATH)
        return bundle["model"], bundle["metrics"]
    return train_and_save()


def predict_one(model, domain, query_rate, nxdomain_ratio, avg_ttl, txt_ratio):
    feats = extract_features(domain, query_rate, nxdomain_ratio, avg_ttl, txt_ratio)
    prob = float(model.predict_proba(pd.DataFrame([feats])[FEATURES])[0][1])
    return prob, feats


def predict_batch(model, df: pd.DataFrame) -> pd.Series:
    return pd.Series(model.predict_proba(to_feature_frame(df)[FEATURES])[:, 1], index=df.index)
