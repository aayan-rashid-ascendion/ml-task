# train.py
import pandas as pd
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import pickle

# 1) dataset URL (change this to another CSV URL if you want)
URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"

# 2) read CSV
df = pd.read_csv(URL)
# expected columns in this example: sepal_length,sepal_width,petal_length,petal_width,species

# 3) feature / target
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
TARGET = "species"

X = df[FEATURES].copy()
y = df[TARGET].copy()

# 4) encode target
le = LabelEncoder()
y_enc = le.fit_transform(y)

# 5) train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

# 6) pipeline and training
pipeline = make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=100, random_state=42))
pipeline.fit(X_train, y_train)

# 7) evaluate
acc = pipeline.score(X_test, y_test)
print(f"Test accuracy: {acc:.4f}")

# 8) compute feature stats so UI sliders can be sensible
feature_stats = {
    "min": X.min().to_dict(),
    "max": X.max().to_dict(),
    "mean": X.mean().to_dict()
}

# 9) save model + encoder + metadata to a pickle file
out = {
    "model": pipeline,
    "label_encoder": le,
    "features": FEATURES,
    "feature_stats": feature_stats
}

with open("model.pickle", "wb") as f:
    pickle.dump(out, f)

print("Saved model to model.pickle")