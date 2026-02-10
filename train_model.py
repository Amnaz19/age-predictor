import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.ensemble import RandomForestClassifier

# Load simulated dataset
df = pd.read_csv("data/fake_tweets.csv")

# Text vectorization
vectorizer = CountVectorizer(max_features=500, stop_words="english")
X = vectorizer.fit_transform(df["text"])
y = df["age_group"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)
print("Accuracy:", model.score(X_test, y_test))

# Save model and vectorizer
with open("model.pkl", "wb") as f:
    pickle.dump({"vectorizer": vectorizer, "model": model}, f)

print("✅ Model trained and saved successfully.")
