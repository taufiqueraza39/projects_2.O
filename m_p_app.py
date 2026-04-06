import streamlit as st
import pandas as pd
import string
import nltk

# the browser tab will show: Medical Report Classifier
st.set_page_config(
    page_title="Medical Report Classifier",
    page_icon="🩺",
    layout="centered"
)

# Download stopwords (run once)
nltk.download('stopwords')
from nltk.corpus import stopwords

# Load dataset
data = pd.read_csv("dataset.csv")

# Store stopwords
stop_words = set(stopwords.words('english'))

# Preprocess function
def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

# Apply preprocessing
data['clean_text'] = data['text'].apply(preprocess)

# TF-IDF
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(ngram_range=(1,2))
X = vectorizer.fit_transform(data['clean_text'])
Y = data['label']

# Train model
from sklearn.naive_bayes import MultinomialNB

model = MultinomialNB()
model.fit(X, Y)

# ---------------- UI ----------------

st.title("🩺 Automated Medical Report Classification")
st.write("Enter a medical report and get predicted disease category")

# Input box
user_input = st.text_area("Enter Medical Report:")

# Button
if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        clean_input = preprocess(user_input)
        vector_input = vectorizer.transform([clean_input])
        prediction = model.predict(vector_input)

        st.success(f"Predicted Category: {prediction[0]}")