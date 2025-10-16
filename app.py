# app.py
import streamlit as st
import joblib
import nltk
import re
import string
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# ensure nltk data (if not present)
nltk.download("punkt", quiet=True)
nltk.download("stopwords", quiet=True)

ps = PorterStemmer()
stop = set(stopwords.words("english"))

def transform_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = nltk.word_tokenize(text)
    tokens = [ps.stem(tok) for tok in tokens if tok.isalpha() and tok not in stop]
    return " ".join(tokens)



@st.cache_resource
def load_models():
    tfidf = joblib.load("vectorizer.pkl")
    model = joblib.load("model.pkl")
    return tfidf, model

def main():
    st.set_page_config(page_title="SMS Spam Detector", layout="centered")
    st.title("📩 SMS Spam Detection (Streamlit)")

    tfidf, model = load_models()

    st.markdown("Enter an SMS message below and click **Predict**.")
    input_sms = st.text_area("Message", height=130, placeholder="Type or paste an SMS message here...")

    if st.button("Predict"):
        if not input_sms.strip():
            st.error("Please enter a message to classify.")
        else:
            cleaned = transform_text(input_sms)
            vect = tfidf.transform([cleaned])
            pred = model.predict(vect)[0]
            # show probability if available
            prob = None
            try:
                prob = model.predict_proba(vect)[0]
            except Exception:
                prob = None

            if pred == 1:
                st.error("🚨 Prediction: SPAM")
            else:
                st.success("✅ Prediction:  NOT SPAM")

            if prob is not None:
                spam_prob = float(prob[1])
                st.write(f"Spam probability: **{spam_prob*100:.2f}%**")

    st.markdown("---")
    st.write("Developer: Make sure `vectorizer.pkl` and `model.pkl` are in the same folder as this app.")
    st.write("To retrain the model, run `python train_model.py`.")

if __name__ == "__main__":
    main()

