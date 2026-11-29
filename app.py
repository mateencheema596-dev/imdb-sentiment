import re, joblib
import streamlit as st

@st.cache_resource
def load_model():
    return joblib.load("sentiment_model.joblib")

model = load_model()

def clean(t):
    t = re.sub(r"<.*?>", " ", t)
    t = re.sub(r"[^a-zA-Z\s]", " ", t)
    return re.sub(r"\s+", " ", t).lower().strip()

st.title("IMDB Sentiment Analysis")
text = st.text_area("Movie review", height=150)

if st.button("Predict"):
    if text.strip():
        pred = model.predict([clean(text)])[0]
        st.success("Positive 😊" if pred == 1 else "Negative 😞")
    else:
        st.warning("Please enter a review.")