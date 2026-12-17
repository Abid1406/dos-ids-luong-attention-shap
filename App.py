import json
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from flask import Flask, render_template, request

app = Flask(__name__)

# 1. Load metadata, scaler, and model checkpoint
with open("artifacts/meta.json", "r") as f:
    meta = json.load(f)

scaler = joblib.load("artifacts/minmax_scaler.joblib")
checkpoint = torch.load("artifacts/dos_ids_luong_sfoa.pt", map_location="cpu")

FEATURE_COLS = meta["feature_columns"]
CLASS_NAMES = meta["classes"]
PARAMS = checkpoint["params"]
NUM_FEATURES = checkpoint["num_features"]


class LuongAttentionDoSIDS(nn.Module):
    def __init__(self, num_features, num_classes, hidden_dim=64, dropout=0.2):
        super().__init__()
        self.proj = nn.Linear(num_features, hidden_dim)
        self.attn = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        h = self.proj(x)
        weights = torch.softmax(self.attn(h), dim=-1)
        context = h * weights
        return self.classifier(self.dropout(context))


model = LuongAttentionDoSIDS(
    num_features=NUM_FEATURES,
    num_classes=len(CLASS_NAMES),
    hidden_dim=PARAMS["hidden_dim"],
    dropout=PARAMS["dropout"],
)
model.load_state_dict(checkpoint["state_dict"])
model.eval()


@app.route("/", methods=["GET", "POST"])
def index():
    results = None
    error = None

    if request.method == "POST":
        file = request.files.get("file")
        if not file or file.filename == "":
            error = "Please upload a CSV file containing network flow features."
        else:
            try:
                df = pd.read_csv(file)
                missing = [c for c in FEATURE_COLS if c not in df.columns]
                if missing:
                    error = f"Missing required columns (showing first 5): {missing[:5]}"
                else:
                    X = df[FEATURE_COLS].apply(pd.to_numeric, errors="coerce").fillna(0.0)
                    X_scaled = scaler.transform(X).astype(np.float32)

                    with torch.no_grad():
                        probs = torch.softmax(model(torch.tensor(X_scaled)), dim=1)
                        conf, preds = probs.max(dim=1)

                    results = []
                    for i in range(min(len(df), 50)):  # Show up to first 50 rows
                        label = CLASS_NAMES[preds[i].item()]
                        results.append({
                            "row": i + 1,
                            "prediction": label,
                            "confidence": f"{conf[i].item() * 100:.2f}%",
                            "is_attack": label.lower() != "benign",
                        })
            except Exception as e:
                error = f"Could not process file: {e}"

    return render_template("index.html", results=results, error=error, num_features=NUM_FEATURES)


if __name__ == "__main__":
    app.run(debug=True)