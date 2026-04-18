from flask import Flask, render_template, request
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

df = pd.read_csv(r"C:\Users\lolla\Documents\Github Projects\6.AI Feed Back Categorizer\reviews.csv")
df['content'] = df['content'].fillna("")

def sentiment(score):
    if score >= 4:
        return "positive"
    elif score == 3:
        return "neutral"
    else:
        return "negative"

df['sentiment'] = df['score'].apply(sentiment)

tfidf = TfidfVectorizer(max_features=5000)
X = tfidf.fit_transform(df['content'])
y = df['sentiment']

model = LogisticRegression(max_iter=1000)
model.fit(X, y)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    text = request.form['review']
    vec = tfidf.transform([text])
    pred = model.predict(vec)[0]
    return f"Sentiment: {pred}"

if __name__ == "__main__":
    app.run(debug=True)