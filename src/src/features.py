"""Feature engineering: turn a DNS record into numbers the ML model can use."""
import math

SUSPICIOUS_TLDS = {"xyz", "top", "tk", "ru", "cn", "click", "gq", "ml", "cf", "work"}

FEATURES = [
    "length", "digit_ratio", "hyphen_count", "subdomain_count", "entropy",
    "vowel_ratio", "suspicious_tld", "query_rate", "nxdomain_ratio",
    "avg_ttl", "txt_ratio",
]


def shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    probs = [text.count(c) / len(text) for c in set(text)]
    return -sum(p * math.log2(p) for p in probs)


def extract_features(domain, query_rate, nxdomain_ratio, avg_ttl, txt_ratio) -> dict:
    domain = str(domain).lower().strip()
    parts = domain.split(".")
    tld = parts[-1] if len(parts) > 1 else ""
    name = ".".join(parts[:-1]) if len(parts) > 1 else domain
    letters = [c for c in name if c.isalpha()]
    return {
        "length": len(domain),
        "digit_ratio": sum(c.isdigit() for c in name) / max(len(name), 1),
        "hyphen_count": name.count("-"),
        "subdomain_count": max(len(parts) - 2, 0),
        "entropy": shannon_entropy(name.replace(".", "")),
        "vowel_ratio": sum(c in "aeiou" for c in letters) / max(len(letters), 1),
        "suspicious_tld": int(tld in SUSPICIOUS_TLDS),
        "query_rate": float(query_rate),
        "nxdomain_ratio": float(nxdomain_ratio),
        "avg_ttl": float(avg_ttl),
        "txt_ratio": float(txt_ratio),
    }
