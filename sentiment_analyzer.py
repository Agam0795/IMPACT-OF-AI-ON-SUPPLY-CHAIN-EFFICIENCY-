# ==============================================================================
# SENTIMENT ANALYSIS PROJECT
# ==============================================================================
# This script performs sentiment analysis on a dataset of text reviews.
# It follows a standard machine learning pipeline:
# 1. Load and inspect the data.
# 2. Preprocess the text data (cleaning, tokenization, stop word removal, lemmatization).
# 3. Convert text into numerical features using TF-IDF Vectorization.
# 4. Split the data into training and testing sets.
# 5. Train a Support Vector Machine (SVM) classifier.
# 6. Evaluate the model's performance on the test set.
# 7. Create a function to predict the sentiment of new, unseen reviews.
# ==============================================================================

# --- Section 1: Import Necessary Libraries ---
print("--- [Step 1/7] Importing libraries... ---")
import pandas as pd
import numpy as np
import re
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# --- Download NLTK data (only needs to be done once) ---
try:
    stopwords.words('english')
except LookupError:
    print("NLTK stopwords not found. Downloading...")
    nltk.download('stopwords')
    print("Download complete.")
try:
    nltk.data.find('corpora/wordnet.zip')
except LookupError:
    print("NLTK WordNet not found. Downloading...")
    nltk.download('wordnet')
    print("Download complete.")

# ==============================================================================
# --- Helper Function to Create Sample Data ---
# ==============================================================================
def create_sample_dataset(filepath='reviews.csv'):
    """Creates a sample CSV file for the project if it doesn't exist."""
    if not os.path.exists(filepath):
        print(f"'{filepath}' not found. Creating a sample dataset.")
        data = {
            'review_text': [
                "This movie was absolutely fantastic and amazing!",
                "I loved every moment of this incredible experience.",
                "Outstanding quality and excellent service.",
                "This is the best product I have ever used.",
                "The app keeps crashing, very frustrating.",
                "I received a defective unit, totally disappointed with the quality.",
                "The customer service was terrible and unhelpful.",
                "Worst experience ever. Would not recommend.",
                "It's neither good nor bad, just average.",
                "The product is decent, nothing revolutionary but it works.",
                "An excellent experience from start to finish. Highly recommend!",
                "Great product with outstanding features.",
                "Highly satisfied with the purchase.",
                "Perfect quality and amazing value.",
                "The plot was predictable and boring."
            ],
            'sentiment': [
                'positive', 'positive', 'positive', 'positive',
                'negative', 'negative', 'negative', 'negative',
                'neutral', 'neutral', 'positive', 'positive',
                'positive', 'positive', 'negative'
            ]
        }
        df = pd.DataFrame(data)
        df.to_csv(filepath, index=False)
        print(f"Sample dataset created at '{filepath}'.")

# ==============================================================================
# --- Main Project Logic ---
# ==============================================================================

# --- Section 2: Load the Dataset ---
print("\n--- [Step 2/7] Loading dataset... ---")
# Create the sample file if it's missing
dataset_path = 'reviews.csv'
create_sample_dataset(dataset_path)

try:
    df = pd.read_csv(dataset_path)
    print("Dataset loaded successfully.")
    print("\nFirst 5 rows of the dataset:")
    print(df.head())
    print("\nSentiment distribution:")
    print(df['sentiment'].value_counts())
except FileNotFoundError:
    print(f"Error: Dataset not found at '{dataset_path}'. Please check the path.")
    exit()

# --- Section 3: Text Preprocessing ---
print("\n--- [Step 3/7] Preprocessing text data... ---")
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    """
    Cleans and prepares text data for feature extraction.
    - Converts to lowercase
    - Removes punctuation and numbers
    - Tokenizes text
    - Removes stop words
    - Lemmatizes words
    """
    # 1. Convert to lowercase and remove non-alphabetic characters
    text = re.sub(r'[^a-zA-Z\s]', '', text, re.I|re.A)
    text = text.lower().strip()

    # 2. Tokenize the text (split into words)
    tokens = text.split()

    # 3. Remove stop words and lemmatize
    cleaned_tokens = [
        lemmatizer.lemmatize(token) for token in tokens if token not in stop_words
    ]

    # 4. Join tokens back into a single string
    return " ".join(cleaned_tokens)

# Apply the preprocessing function to the review column
df['cleaned_text'] = df['review_text'].apply(preprocess_text)
print("Text preprocessing complete.")
print("\nDataset after cleaning (first 5 rows):")
print(df[['review_text', 'cleaned_text', 'sentiment']].head())


# --- Section 4: Feature Extraction (TF-IDF) ---
print("\n--- [Step 4/7] Performing TF-IDF feature extraction... ---")
# Initialize the TF-IDF Vectorizer
# max_features limits the number of features to the most frequent 2000 words
tfidf_vectorizer = TfidfVectorizer(max_features=2000, ngram_range=(1,2))

# Fit the vectorizer to the cleaned text and transform it into a matrix
X = tfidf_vectorizer.fit_transform(df['cleaned_text']).toarray()
y = df['sentiment']

print("TF-IDF feature extraction complete.")
print(f"Shape of feature matrix (X): {X.shape}")
print(f"Shape of target vector (y): {y.shape}")


# --- Section 5: Split Data into Training and Testing Sets ---
print("\n--- [Step 5/7] Splitting data into training and testing sets... ---")
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,  # 20% of the data will be used for testing
    random_state=42, # Ensures reproducibility
    stratify=y       # Keeps the same sentiment proportion in train and test sets
)
print("Data splitting complete.")
print(f"Training set size: {X_train.shape[0]} samples")
print(f"Testing set size: {X_test.shape[0]} samples")


# --- Section 6: Train the SVM Model ---
print("\n--- [Step 6/7] Training the Support Vector Machine (SVM) model... ---")
# Initialize the SVM classifier
# - kernel='linear' is often a good choice for text classification
# - C=1 is the regularization parameter
# - probability=True allows us to get prediction probabilities later
svm_model = SVC(kernel='linear', C=1.0, random_state=42, probability=True)

# Train the model on the training data
svm_model.fit(X_train, y_train)
print("SVM model training complete.")


# --- Section 7: Evaluate the Model ---
print("\n--- [Step 7/7] Evaluating the model's performance... ---")
# Make predictions on the test data
y_pred = svm_model.predict(X_test)

# Calculate and print performance metrics
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)
class_report = classification_report(y_test, y_pred)

print(f"Model Accuracy: {accuracy:.2f}")
print("\nConfusion Matrix:")
print(conf_matrix)
print("\nClassification Report:")
print(class_report)


# ==============================================================================
# --- Prediction on New Data ---
# ==============================================================================
def predict_sentiment(review_text):
    """
    Predicts the sentiment of a new, single review text.
    """
    # 1. Preprocess the new review using the same steps
    cleaned_review = preprocess_text(review_text)

    # 2. Transform the cleaned review using the FITTED tfidf_vectorizer
    review_vector = tfidf_vectorizer.transform([cleaned_review]).toarray()

    # 3. Predict the sentiment using the TRAINED svm_model
    prediction = svm_model.predict(review_vector)
    prediction_proba = svm_model.predict_proba(review_vector)

    # Get the confidence score for the predicted class
    confidence = np.max(prediction_proba)

    return prediction[0], confidence

# --- Example Usage ---
print("\n--- Testing the model with new reviews ---")
new_reviews = [
    "The performance was breathtaking and absolutely wonderful!",
    "I am completely disappointed with the product quality and the support.",
    "It was an okay experience, not great but not terrible either."
]

for review in new_reviews:
    sentiment, conf = predict_sentiment(review)
    print(f"\nReview: '{review}'")
    print(f"Predicted Sentiment: {sentiment.upper()} (Confidence: {conf:.2f})")

print("\n--- Project Execution Complete ---")
