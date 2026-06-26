# Fake Message Detection using Machine Learning

# Import required libraries
import pandas as pd
import numpy as np
import re
import string
import nltk

# Download stopwords if needed
nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

# -------------------------------
# 1. Load Dataset
# -------------------------------
# SMS Spam dataset in CSV format with columns: label, message
# Replace 'spam.csv' with your dataset path if necessary
raw_data = pd.read_csv('spam.csv', encoding='latin-1')

# Keep only relevant columns
data = raw_data[['v1', 'v2']].copy()
data.columns = ['label', 'message']

# Drop missing values and reset index
data = data.dropna(subset=['label', 'message']).reset_index(drop=True)

# Convert labels to numeric (spam = 1, ham = 0)
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

# -------------------------------
# 2. Text Preprocessing
# -------------------------------
stop_words = set(stopwords.words('english'))

emoji_pattern = re.compile(
    "[" 
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F680-\U0001F6FF"  # transport & map symbols
    "\U0001F1E0-\U0001F1FF"  # flags (iOS)
    "]+", flags=re.UNICODE)


def clean_text(text):
    if not isinstance(text, str):
        return ''

    text = text.lower()
    text = emoji_pattern.sub(' ', text)
    text = re.sub(r'http\S+|www\.\S+', ' ', text)
    text = re.sub(r'\d+', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()

    tokens = [token for token in text.split() if token not in stop_words]
    return ' '.join(tokens)

# Apply cleaning function
data['cleaned_message'] = data['message'].apply(clean_text)

# -------------------------------
# 3. Train-Test Split
# -------------------------------
X = data['cleaned_message']
y = data['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -------------------------------
# 4. Build Pipeline and Train Model
# -------------------------------
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(ngram_range=(1, 2), max_df=0.95, min_df=3)),
    ('clf', LogisticRegression(solver='liblinear', class_weight='balanced', random_state=42, max_iter=1000))
])

pipeline.fit(X_train, y_train)

# -------------------------------
# 5. Model Evaluation
# -------------------------------
y_pred = pipeline.predict(X_test)

#print('\nModel Evaluation Metrics:')
#print('Accuracy :', round(accuracy_score(y_test, y_pred), 4))
#print('Precision:', round(precision_score(y_test, y_pred), 4))
#print('Recall   :', round(recall_score(y_test, y_pred), 4))
#print('F1 Score :', round(f1_score(y_test, y_pred), 4))
#print('\nClassification Report:')
#print(classification_report(y_test, y_pred, target_names=['ham', 'spam']))

# -------------------------------
# 6. Custom Prediction Function
# -------------------------------
def predict_message(message):
    cleaned = clean_text(message)
    prediction = pipeline.predict([cleaned])[0]
    return 'Fake / Spam Message' if prediction == 1 else 'Real / Genuine Message'

# -------------------------------
# 7. Test with Custom Input
# -------------------------------
print('\nCustom Message Prediction:')
sample_message = input("Enter a message to classify: ")
print('Message:', sample_message)
print('Prediction:', predict_message(sample_message))
