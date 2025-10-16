import joblib
from train_model import transform_text  # use same preprocessing

tfidf = joblib.load("vectorizer.pkl")
model = joblib.load("model.pkl")

def predict_text(s):
    cleaned = transform_text(s)
    vect = tfidf.transform([cleaned])
    pred = model.predict(vect)[0]
    prob = model.predict_proba(vect)[0][1] if hasattr(model, "predict_proba") else None
    return pred, prob

tests = [
    "Congratulations! You have won a free iPhone. Click here to claim.",
    "Hey man, let's meet at 7pm tonight.",
    "URGENT! Your account has been compromised. Verify now.",
    "Can you send the assignment by evening?"
]

for t in tests:
    p, pr = predict_text(t)
    print(t, "=>", "SPAM" if p==1 else "NOT SPAM", f"prob={pr:.2f}" if pr is not None else "")
