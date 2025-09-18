import streamlit as st
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# --- Download NLTK resources (first run only) ---
nltk.download("stopwords")
nltk.download("wordnet")

# --- Preprocessing ---
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    text = re.sub(r"[^a-zA-Z]", " ", text.lower())
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return " ".join(words)

# --- Load saved model and vectorizer ---
model = joblib.load("fake_news_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

# --- Streamlit UI ---
st.title("📰 Fake News Detection App")
st.write("Paste a news snippet below and check if it's **Fake (0)** or **Real (1)**")

user_input = st.text_area("Enter news text here:")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        processed = preprocess_text(user_input)
        vectorized = tfidf.transform([processed])
        prediction = model.predict(vectorized)[0]
        label = "🟢 Real News" if prediction == 1 else "🔴 Fake News"
        st.subheader(label)
