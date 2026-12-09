"""Train the model from the terminal:  python train.py"""
from src.model import train_and_save

if __name__ == "__main__":
    _, m = train_and_save()
    print(f"Accuracy: {m['accuracy']:.2%}\n")
    print(m["report"])
    print("Confusion matrix:", m["cm"])
    print("Model saved to models/dns_model.joblib")