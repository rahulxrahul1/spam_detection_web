# ===============================
# Intelligent Spam Detection Model
# ===============================

import pandas as pd
import re
import nltk
import joblib

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

nltk.download('stopwords')

# ===============================
# Module 1 — Load Dataset
# ===============================

data = pd.read_csv(
    "spam.csv",
    sep='\t',
    names=['label','message']
)

print("Dataset Loaded:", data.shape)


# ===============================
# Module 2 — Preprocessing
# ===============================

ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = re.sub('[^a-zA-Z]', ' ', str(text))
    text = text.lower()
    words = text.split()
    words = [ps.stem(w) for w in words if w not in stop_words]
    return " ".join(words)

data['clean_message'] = data['message'].apply(preprocess)


# ===============================
# Module 3 — Feature Extraction
# ===============================

tfidf = TfidfVectorizer(max_features=3000)
X = tfidf.fit_transform(data['clean_message']).toarray()

y = data['label'].map({'ham':0, 'spam':1})


# ===============================
# Module 4 — Model Training
# ===============================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

model = MultinomialNB()
model.fit(X_train, y_train)

print("Model Training Completed")


# ===============================
# Module 5 — Evaluation
# ===============================

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print("Accuracy:", acc)


# ===============================
# Module 6 — Save Model
# ===============================

joblib.dump(model, "model.pkl")
joblib.dump(tfidf, "vectorizer.pkl")

print("Model Saved Successfully!")