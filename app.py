from flask import Flask, render_template, request
import joblib
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

app = Flask(__name__)

# Load model
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.lower()
    words = text.split()
    words = [ps.stem(w) for w in words if w not in stop_words]
    return " ".join(words)

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    email = request.form.get('message', '')
    cleaned = preprocess(email)
    vector = vectorizer.transform([cleaned])
    pred = model.predict(vector)[0]
    prediction = 'Spam' if pred == 1 else 'Not Spam'

    return render_template('index.html', prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)