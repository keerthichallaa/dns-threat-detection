"""Creates a synthetic DNS dataset (normal vs suspicious) for training.

To use REAL data instead, put a CSV at data/real_dns.csv with columns:
domain, query_rate, nxdomain_ratio, avg_ttl, txt_ratio, label   (label: 0=normal, 1=suspicious)
"""
import random
import string
from pathlib import Path

import pandas as pd

from .features import SUSPICIOUS_TLDS, extract_features

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

WORDS = ["google", "youtube", "amazon", "college", "github", "wikipedia", "news",
         "mail", "shop", "bank", "school", "cloud", "music", "photo", "travel",
         "health", "sports", "learn", "tech", "market", "online", "student"]


def _normal(rng):
    name = rng.choice(WORDS) + rng.choice(["", "-" + rng.choice(WORDS)])
    prefix = rng.choice(["", "www.", "mail.", "api."])
    domain = f"{prefix}{name}.{rng.choice(['com', 'org', 'in', 'edu', 'net'])}"
    row = {
        "domain": domain,
        "query_rate": rng.uniform(1, 25),
        "nxdomain_ratio": rng.uniform(0, 0.08),
        "avg_ttl": rng.uniform(300, 86400),
        "txt_ratio": rng.uniform(0, 0.05),
        "label": 0,
    }
    return row


def _suspicious(rng):
    chars = string.ascii_lowercase + string.digits
    name = "".join(rng.choice(chars) for _ in range(rng.randint(10, 28)))  # DGA-like
    prefix = rng.choice(["", "", "x7.", "cdn.", "a1.b2."])
    domain = f"{prefix}{name}.{rng.choice(sorted(SUSPICIOUS_TLDS))}"
    row = {
        "domain": domain,
        "query_rate": rng.uniform(40, 500),
        "nxdomain_ratio": rng.uniform(0.25, 0.95),
        "avg_ttl": rng.uniform(0, 300),
        "txt_ratio": rng.uniform(0.1, 0.9),
        "label": 1,
    }
    return row


def generate_raw(n: int = 4000, seed: int = 42) -> pd.DataFrame:
    rng = random.Random(seed)
    return pd.DataFrame([_normal(rng) if i % 2 == 0 else _suspicious(rng) for i in range(n)])


def load_training_data(n: int = 4000, seed: int = 42) -> pd.DataFrame:
    """Return raw rows (domain + traffic stats + label). Uses real CSV if present."""
    real = DATA_DIR / "real_dns.csv"
    raw = pd.read_csv(real) if real.exists() else generate_raw(n, seed)
    DATA_DIR.mkdir(exist_ok=True)
    raw.to_csv(DATA_DIR / "dns_dataset.csv", index=False)
    return raw


def to_feature_frame(raw: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([
        extract_features(r.domain, r.query_rate, r.nxdomain_ratio, r.avg_ttl, r.txt_ratio)
        for r in raw.itertuples()
    ])
