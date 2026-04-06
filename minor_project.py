import pandas as pd
import string
import nltk

# Download stopwords (run once)
nltk.download('stopwords')
from nltk.corpus import stopwords

# Load dataset
data = pd.read_csv("dataset.csv")

# Store stopwords once (IMPORTANT FIX)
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

# Better TF-IDF (IMPORTANT FIX)
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(ngram_range=(1,2))  # captures phrases
X = vectorizer.fit_transform(data['clean_text'])
Y = data['label']

# Split data (IMPORTANT FIX)
from sklearn.model_selection import train_test_split

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

# Train Model
from sklearn.naive_bayes import MultinomialNB

model = MultinomialNB()
model.fit(X_train, Y_train)

# Test Accuracy
from sklearn.metrics import accuracy_score

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(Y_test, y_pred))

# --- USER INPUT LOOP ---
while True:
    print("\nEnter a medical report (or type 'exit' to quit):")
    user_input = input()

    if user_input.lower() == 'exit':
        print("Exiting program...")
        break

    if user_input.strip() == "":
        print("Please enter valid text.")
        continue

    # Preprocess input
    clean_input = preprocess(user_input)
    vector_input = vectorizer.transform([clean_input])

    # Predict
    prediction = model.predict(vector_input)

    print("Predicted Category:", prediction[0])