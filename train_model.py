# # train_model.py
# import pandas as pd
# import numpy as np
# import re
# import nltk
# import joblib
# import string
# from nltk.corpus import stopwords
# from nltk.stem.porter import PorterStemmer
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.model_selection import train_test_split
# from sklearn.naive_bayes import MultinomialNB
# from sklearn.metrics import classification_report, accuracy_score, f1_score

# # 1) NLTK resources (will download once)
# nltk.download("punkt")
# nltk.download("stopwords")

# ps = PorterStemmer()
# stop = set(stopwords.words("english"))

# def transform_text(text: str) -> str:
#     text = str(text).lower()
#     # remove non-alphanumeric characters (keep spaces)
#     text = re.sub(r"[^a-z0-9\s]", " ", text)
#     # tokenize
#     tokens = nltk.word_tokenize(text)
#     # remove stopwords and non-alpha tokens, then stem
#     tokens = [ps.stem(tok) for tok in tokens if tok.isalpha() and tok not in stop]
#     return " ".join(tokens)

# def main():
#     # 2) Load CSV (adjust path if needed)
#     # Common SMS spam dataset: ensure you have spam.csv in this folder
#     df = pd.read_csv("spam.csv", encoding="latin1")  # if it fails, try encoding='cp1252'
#     # Many spam.csv variants have extra cols, keep only v1(label), v2(text)
#     if "v1" in df.columns and "v2" in df.columns:
#         df = df[["v1", "v2"]]
#         df.columns = ["label", "text"]
#     else:
#         # fallback: try common column names
#         if "label" not in df.columns or "text" not in df.columns:
#             raise ValueError("CSV must contain label/text columns (v1/v2 or label/text).")

#     # map target
#     df["target"] = df["label"].map({"ham": 0, "spam": 1})
#     # preprocess
#     df["transformed_text"] = df["text"].apply(transform_text)

#     # TF-IDF
#     tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
#     X = tfidf.fit_transform(df["transformed_text"])
#     y = df["target"].values

#     # split & train
#     X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
#     model = MultinomialNB()
#     model.fit(X_train, y_train)

#     # eval
#     preds = model.predict(X_test)
#     print("Accuracy:", accuracy_score(y_test, preds))
#     print("F1-score:", f1_score(y_test, preds))
#     print(classification_report(y_test, preds, digits=4))

#     # save artifacts
#     joblib.dump(tfidf, "vectorizer.pkl")
#     joblib.dump(model, "model.pkl")
#     print("Saved vectorizer.pkl and model.pkl")

# if __name__ == "__main__":
#     main()



# train_model.py
import pandas as pd
import re
import nltk
import joblib
import numpy as np
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix

# -------- NLTK setup (run once) ----------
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

def main():
    # 1) Load dataset - spam.csv must be in the same folder
    df = pd.read_csv("spam.csv", encoding="latin1", low_memory=False)

    # handle common formats: columns could be v1/v2 or label/message
    if "v1" in df.columns and "v2" in df.columns:
        df = df[["v1", "v2"]].rename(columns={"v1":"label", "v2":"text"})
    elif "label" in df.columns and "message" in df.columns:
        df = df[["label", "message"]].rename(columns={"label":"label", "message":"text"})
    elif "label" in df.columns and "text" in df.columns:
        df = df[["label","text"]]
    else:
        raise ValueError("spam.csv must contain label/text columns (v1/v2 or label/message).")

    # 2) Map labels: ham -> 0, spam -> 1
    df["target"] = df["label"].map({"ham":0, "spam":1})
    if df["target"].isnull().any():
        # If mapping failed, try lower-case mapping
        df["target"] = df["label"].str.lower().map({"ham":0, "spam":1})

    # Quick check class counts
    print("Class distribution:\n", df["target"].value_counts(normalize=False))

    # 3) Preprocess text
    df["transformed_text"] = df["text"].fillna("").apply(transform_text)

    # 4) Features and labels
    X = df["transformed_text"]
    y = df["target"].astype(int)

    # 5) Train-test split (STRATIFY to keep class balance)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 6) Vectorize + Model
    tfidf = TfidfVectorizer(max_features=3000, ngram_range=(1,2))
    X_train_vec = tfidf.fit_transform(X_train)
    X_test_vec = tfidf.transform(X_test)

    model = LogisticRegression(class_weight="balanced", max_iter=1000, solver="liblinear")
    model.fit(X_train_vec, y_train)

    # 7) Evaluate
    preds = model.predict(X_test_vec)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    print(f"Accuracy: {acc:.4f}")
    print(f"F1-score: {f1:.4f}")
    print("Classification report:\n", classification_report(y_test, preds, digits=4))
    print("Confusion matrix:\n", confusion_matrix(y_test, preds))

    # 8) Save artifacts (vectorizer + model) - app.py expects these filenames
    joblib.dump(tfidf, "vectorizer.pkl")
    joblib.dump(model, "model.pkl")
    print("Saved vectorizer.pkl and model.pkl")

if __name__ == "__main__":
    main()
