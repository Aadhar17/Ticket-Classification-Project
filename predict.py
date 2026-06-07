import joblib
import re
import string

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

model = joblib.load('../model/ticket_classifier.pkl')

vectorizer = joblib.load(
    '../model/tfidf_vectorizer.pkl'
)

stop_words = set(stopwords.words('english'))

lemmatizer = WordNetLemmatizer()

def preprocess_text(text):

    text = text.lower()

    text = text.translate(
        str.maketrans('', '', string.punctuation)
    )

    text = re.sub(r'\d+', '', text)

    tokens = word_tokenize(text)

    tokens = [
        word
        for word in tokens
        if word not in stop_words
    ]

    tokens = [
        lemmatizer.lemmatize(word, pos='v')
        for word in tokens
    ]

    return " ".join(tokens)

def predict_ticket(ticket_text):

    processed_text = preprocess_text(
        ticket_text
    )

    vectorized_text = vectorizer.transform(
        [processed_text]
    )

    prediction = model.predict(
        vectorized_text
    )

    return prediction[0]

sample_ticket = """
I cannot connect to my WiFi network.
The connection keeps dropping.
"""

print(
    predict_ticket(sample_ticket)
)