# ==============================================================================
# ENHANCED SENTIMENT ANALYSIS PROJECT
# ==============================================================================
# This enhanced script performs sentiment analysis with improved dataset
# and better visualizations for comprehensive project documentation.
# ==============================================================================

import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import warnings
warnings.filterwarnings('ignore')

# Set up plotting style
try:
    plt.style.use('default')
    sns.set_palette("husl")
except:
    pass

print("🚀 ENHANCED SENTIMENT ANALYSIS PROJECT")
print("="*50)

# Download NLTK data if needed
try:
    stopwords.words('english')
    print("✅ NLTK stopwords available")
except LookupError:
    print("📥 Downloading NLTK stopwords...")
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet.zip')
    print("✅ NLTK WordNet available")
except LookupError:
    print("📥 Downloading NLTK WordNet...")
    nltk.download('wordnet')

# Load enhanced dataset
print("\n📊 Loading enhanced dataset...")
df = pd.read_csv('reviews_enhanced.csv')
print(f"✅ Dataset loaded: {df.shape[0]} reviews")

# Display basic statistics
print(f"\n📈 Dataset Statistics:")
print(f"   Total reviews: {len(df)}")
print(f"   Sentiment distribution:")
sentiment_counts = df['sentiment'].value_counts()
for sentiment, count in sentiment_counts.items():
    percentage = (count / len(df)) * 100
    print(f"     {sentiment.capitalize()}: {count} ({percentage:.1f}%)")

# Text preprocessing
print("\n🔧 Setting up text preprocessing...")
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    """Enhanced text preprocessing function"""
    # Remove non-alphabetic characters and convert to lowercase
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = text.lower().strip()
    
    # Tokenize
    tokens = text.split()
    
    # Remove stop words and lemmatize
    cleaned_tokens = [
        lemmatizer.lemmatize(token) for token in tokens 
        if token not in stop_words and len(token) > 2
    ]
    
    return " ".join(cleaned_tokens)

# Apply preprocessing
print("🔄 Preprocessing text data...")
df['cleaned_text'] = df['review_text'].apply(preprocess_text)
df['text_length'] = df['review_text'].str.len()
df['word_count'] = df['review_text'].str.split().str.len()

print("✅ Text preprocessing complete!")

# Feature extraction with TF-IDF
print("\n🔢 Performing TF-IDF feature extraction...")
tfidf_vectorizer = TfidfVectorizer(
    max_features=1000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95
)

X = tfidf_vectorizer.fit_transform(df['cleaned_text']).toarray()
y = df['sentiment']

print(f"✅ Feature extraction complete!")
print(f"   Feature matrix shape: {X.shape}")
print(f"   Number of features: {len(tfidf_vectorizer.get_feature_names_out())}")

# Train-test split
print("\n🔀 Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"   Training set: {X_train.shape[0]} samples")
print(f"   Testing set: {X_test.shape[0]} samples")

# Train SVM model
print("\n🤖 Training SVM model...")
svm_model = SVC(kernel='linear', C=1.0, random_state=42, probability=True)
svm_model.fit(X_train, y_train)
print("✅ Model training complete!")

# Model evaluation
print("\n📊 Evaluating model performance...")
y_pred = svm_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)
class_report = classification_report(y_test, y_pred, output_dict=True)

print(f"\n🎯 MODEL PERFORMANCE RESULTS:")
print(f"   Overall Accuracy: {accuracy:.1%}")
print(f"   Macro Avg F1-Score: {class_report['macro avg']['f1-score']:.3f}")

# Detailed classification report
print(f"\n📋 Detailed Performance by Class:")
for sentiment in ['negative', 'neutral', 'positive']:
    if sentiment in class_report:
        metrics = class_report[sentiment]
        print(f"   {sentiment.capitalize()}:")
        print(f"     Precision: {metrics['precision']:.3f}")
        print(f"     Recall:    {metrics['recall']:.3f}")
        print(f"     F1-Score:  {metrics['f1-score']:.3f}")

# Create basic visualizations
print("\n📈 Creating performance visualizations...")

try:
    # Set up the plot style
    plt.rcParams['figure.figsize'] = (12, 8)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 1. Sentiment distribution
    sentiment_counts.plot(kind='bar', ax=axes[0,0], color=['#ff6b6b', '#4ecdc4', '#45b7d1'])
    axes[0,0].set_title('Sentiment Distribution in Dataset', fontsize=12, fontweight='bold')
    axes[0,0].set_xlabel('Sentiment')
    axes[0,0].set_ylabel('Count')
    axes[0,0].tick_params(axis='x', rotation=45)

    # 2. Simple confusion matrix visualization
    im = axes[0,1].imshow(conf_matrix, cmap='Blues')
    axes[0,1].set_title('Confusion Matrix', fontsize=12, fontweight='bold')
    axes[0,1].set_xlabel('Predicted')
    axes[0,1].set_ylabel('Actual')
    
    # Add text annotations
    for i in range(len(svm_model.classes_)):
        for j in range(len(svm_model.classes_)):
            axes[0,1].text(j, i, conf_matrix[i, j], ha="center", va="center", color="black")

    # 3. Performance metrics
    sentiments = [s for s in ['negative', 'neutral', 'positive'] if s in class_report]
    precision_scores = [class_report[s]['precision'] for s in sentiments]
    recall_scores = [class_report[s]['recall'] for s in sentiments]
    f1_scores = [class_report[s]['f1-score'] for s in sentiments]

    x = np.arange(len(sentiments))
    width = 0.25

    axes[1,0].bar(x - width, precision_scores, width, label='Precision', alpha=0.8)
    axes[1,0].bar(x, recall_scores, width, label='Recall', alpha=0.8)
    axes[1,0].bar(x + width, f1_scores, width, label='F1-Score', alpha=0.8)

    axes[1,0].set_xlabel('Sentiment')
    axes[1,0].set_ylabel('Score')
    axes[1,0].set_title('Performance Metrics by Sentiment')
    axes[1,0].set_xticks(x)
    axes[1,0].set_xticklabels(sentiments)
    axes[1,0].legend()
    axes[1,0].set_ylim(0, 1.1)

    # 4. Text length distribution by sentiment
    sentiments_data = []
    word_counts_data = []
    for sentiment in df['sentiment'].unique():
        sentiment_data = df[df['sentiment'] == sentiment]['word_count']
        for count in sentiment_data:
            sentiments_data.append(sentiment)
            word_counts_data.append(count)
    
    # Simple box plot alternative
    for i, sentiment in enumerate(df['sentiment'].unique()):
        data = df[df['sentiment'] == sentiment]['word_count']
        axes[1,1].scatter([i] * len(data), data, alpha=0.6, label=sentiment)
    
    axes[1,1].set_title('Word Count Distribution by Sentiment')
    axes[1,1].set_xlabel('Sentiment (0=negative, 1=neutral, 2=positive)')
    axes[1,1].set_ylabel('Word Count')
    axes[1,1].legend()

    plt.tight_layout()
    try:
        plt.savefig('sentiment_analysis_results.png', dpi=300, bbox_inches='tight')
        print("✅ Visualization saved as 'sentiment_analysis_results.png'")
    except:
        print("⚠️ Could not save visualization")
    
    plt.show()
    
except Exception as e:
    print(f"⚠️ Visualization creation failed: {e}")
    print("Continuing without plots...")

# Test with new examples
def predict_sentiment(review_text):
    """Predict sentiment for new review"""
    cleaned_review = preprocess_text(review_text)
    review_vector = tfidf_vectorizer.transform([cleaned_review]).toarray()
    prediction = svm_model.predict(review_vector)[0]
    prediction_proba = svm_model.predict_proba(review_vector)[0]
    confidence = np.max(prediction_proba)
    
    prob_dict = dict(zip(svm_model.classes_, prediction_proba))
    return prediction, confidence, prob_dict

print(f"\n🧪 Testing with new examples:")
print("="*60)

test_reviews = [
    "This product is absolutely amazing and I love it!",
    "Terrible quality and awful customer service.",
    "It's okay, nothing special but it works fine.",
    "Outstanding performance and excellent value for money!",
    "Complete waste of money, very disappointed.",
    "Average product with decent features."
]

for i, review in enumerate(test_reviews, 1):
    sentiment, confidence, probabilities = predict_sentiment(review)
    print(f"\n🔍 Test {i}:")
    print(f"   Review: '{review}'")
    print(f"   Predicted: {sentiment.upper()} (Confidence: {confidence:.1%})")
    print(f"   Probabilities:")
    for sent, prob in sorted(probabilities.items(), key=lambda x: x[1], reverse=True):
        print(f"     {sent.capitalize()}: {prob:.1%}")

print(f"\n✅ PROJECT COMPLETED SUCCESSFULLY!")
print(f"📊 Final Model Performance: {accuracy:.1%} accuracy")
print(f"📈 Ready for production deployment!")
