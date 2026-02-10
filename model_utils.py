import pickle

with open("model.pkl", "rb") as f:
    data = pickle.load(f)

vectorizer = data["vectorizer"]
model = data["model"]

def predict_age_group(text):
    X = vectorizer.transform([text])
    pred = model.predict(X)[0]
    return pred
