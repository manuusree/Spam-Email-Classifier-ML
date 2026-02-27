# Spam-Email-Classifier-ML
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Sample dataset
data = {
    "text": [
        "Win money now",
        "Hello friend how are you",
        "Free offer just click",
        "Let's meet tomorrow",
        "Claim your prize"
    ],
    "label": [1, 0, 1, 0, 1]
}

df = pd.DataFrame(data)

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["text"])
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = MultinomialNB()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))

# Test custom message
msg = ["Congratulations! You won a free ticket"]
msg_vec = vectorizer.transform(msg)
print("Spam Prediction:", model.predict(msg_vec))
