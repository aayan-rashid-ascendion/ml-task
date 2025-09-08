# app.py
import streamlit as st
import numpy as np
import pandas as pd
import pickle

@st.cache_resource
def load_artifacts(path="model.pickle"):
    with open(path, "rb") as f:
        obj = pickle.load(f)
    return obj

obj = load_artifacts("model.pickle")
model = obj["model"]
le = obj["label_encoder"]
FEATURES = obj["features"]
FEATURE_STATS = obj["feature_stats"]

st.set_page_config(page_title="Iris classifier", layout="centered")
st.title("Iris classification (RandomForest)")

st.markdown("Enter flower measurements and press **Predict**.")

# build input widgets dynamically using stats saved when training
inputs = {}
cols = st.columns(2)
for i, feat in enumerate(FEATURES):
    minv = float(FEATURE_STATS["min"][feat])
    maxv = float(FEATURE_STATS["max"][feat])
    meanv = float(FEATURE_STATS["mean"][feat])
    col = cols[i % 2]
    # use number_input — you can adjust step/format as needed
    inputs[feat] = col.number_input(
        label=feat.replace("_", " ").title(),
        min_value=0.0,
        max_value=100.0,
        value=meanv,
        format="%.2f",
        step=0.1,
    )

# Predict button
if st.button("Predict"):
    X = np.array([[inputs[feat] for feat in FEATURES]])
    pred_encoded = model.predict(X)
    pred_label = le.inverse_transform(pred_encoded)[0]
    st.success(f"Predicted class: **{pred_label}**")

    # probabilities
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        class_names = le.inverse_transform(np.arange(len(probs)))
        prob_df = pd.DataFrame({"class": class_names, "probability": probs})
        st.write("Probabilities:")
        st.dataframe(prob_df.sort_values("probability", ascending=False).reset_index(drop=True))

st.markdown("---")
st.markdown("### Or upload a CSV for batch predictions")
st.markdown(f"CSV must contain these columns: `{', '.join(FEATURES)}` (exact names).")

uploaded = st.file_uploader("Upload CSV", type=["csv"])
if uploaded:
    df = pd.read_csv(uploaded)
    if not set(FEATURES).issubset(df.columns):
        st.error(f"CSV is missing required columns. Required: {', '.join(FEATURES)}")
    else:
        X_batch = df[FEATURES].values
        preds = model.predict(X_batch)
        labels = le.inverse_transform(preds)
        out = df.copy()
        out["prediction"] = labels
        st.write("First 20 predictions:")
        st.dataframe(out.head(20))
        st.download_button("Download predictions CSV", out.to_csv(index=False).encode("utf-8"), "preds.csv")
