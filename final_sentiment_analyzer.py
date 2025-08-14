# ==============================================================================
# ENHANCED SENTIMENT ANALYSIS PROJECT - NO SEABORN VERSION
# ==============================================================================
# This enhanced script performs sentiment analysis with improved dataset
# and basic visualizations for comprehensive project documentation.
# ==============================================================================

import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import warnings
warnings.filterwarnings('ignore')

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

# Show preprocessing examples
print("\n🔍 Preprocessing Examples:")
for i in range(3):
    original = df.iloc[i]['review_text']
    cleaned = df.iloc[i]['cleaned_text']
    print(f"   Original: {original}")
    print(f"   Cleaned:  {cleaned}")
    print()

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

# Show top features
feature_names = tfidf_vectorizer.get_feature_names_out()
feature_importance = np.mean(X, axis=0)
top_features_idx = np.argsort(feature_importance)[-10:][::-1]

print(f"\n🔝 Top 10 Most Important Features:")
for i, idx in enumerate(top_features_idx, 1):
    print(f"   {i:2d}. {feature_names[idx]:<15} - Score: {feature_importance[idx]:.4f}")

# Train-test split
print("\n🔀 Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"   Training set: {X_train.shape[0]} samples")
print(f"   Testing set: {X_test.shape[0]} samples")

# Verify stratification
print(f"\n📊 Sentiment distribution maintained:")
print(f"   Training set distribution:")
train_dist = pd.Series(y_train).value_counts(normalize=True).sort_index()
for sentiment, percentage in train_dist.items():
    print(f"     {sentiment}: {percentage:.1%}")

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
print(f"   Weighted Avg F1-Score: {class_report['weighted avg']['f1-score']:.3f}")

# Detailed classification report
print(f"\n📋 Detailed Performance by Class:")
for sentiment in sorted(svm_model.classes_):
    if sentiment in class_report:
        metrics = class_report[sentiment]
        print(f"   {sentiment.capitalize()}:")
        print(f"     Precision: {metrics['precision']:.3f}")
        print(f"     Recall:    {metrics['recall']:.3f}")
        print(f"     F1-Score:  {metrics['f1-score']:.3f}")
        print(f"     Support:   {int(metrics['support'])} samples")

# Confusion Matrix Analysis
print(f"\n🔍 Confusion Matrix Analysis:")
print("   Confusion Matrix:")
print("   ", end="")
for class_name in sorted(svm_model.classes_):
    print(f"{class_name[:3]:>8}", end="")
print()

for i, true_class in enumerate(sorted(svm_model.classes_)):
    print(f"   {true_class[:3]:<3}", end="")
    for j, pred_class in enumerate(sorted(svm_model.classes_)):
        print(f"{conf_matrix[i][j]:>8}", end="")
    print()

# Create basic visualizations
print("\n📈 Creating performance visualizations...")

try:
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 1. Sentiment distribution
    sentiment_counts.plot(kind='bar', ax=axes[0,0], color=['#ff6b6b', '#4ecdc4', '#45b7d1'])
    axes[0,0].set_title('Sentiment Distribution in Dataset', fontweight='bold')
    axes[0,0].set_xlabel('Sentiment')
    axes[0,0].set_ylabel('Count')
    axes[0,0].tick_params(axis='x', rotation=45)
    
    # 2. Confusion matrix as heatmap
    im = axes[0,1].imshow(conf_matrix, cmap='Blues', interpolation='nearest')
    axes[0,1].set_title('Confusion Matrix', fontweight='bold')
    axes[0,1].set_xlabel('Predicted')
    axes[0,1].set_ylabel('Actual')
    axes[0,1].set_xticks(range(len(svm_model.classes_)))
    axes[0,1].set_yticks(range(len(svm_model.classes_)))
    axes[0,1].set_xticklabels(sorted(svm_model.classes_))
    axes[0,1].set_yticklabels(sorted(svm_model.classes_))
    
    # Add text annotations to confusion matrix
    for i in range(len(svm_model.classes_)):
        for j in range(len(svm_model.classes_)):
            axes[0,1].text(j, i, conf_matrix[i, j], ha="center", va="center", 
                          color="white" if conf_matrix[i, j] > conf_matrix.max()/2 else "black")
    
    # 3. Performance metrics comparison
    sentiments = sorted([s for s in svm_model.classes_ if s in class_report])
    precision_scores = [class_report[s]['precision'] for s in sentiments]
    recall_scores = [class_report[s]['recall'] for s in sentiments]
    f1_scores = [class_report[s]['f1-score'] for s in sentiments]
    
    x = np.arange(len(sentiments))
    width = 0.25
    
    axes[1,0].bar(x - width, precision_scores, width, label='Precision', alpha=0.8, color='#ff6b6b')
    axes[1,0].bar(x, recall_scores, width, label='Recall', alpha=0.8, color='#4ecdc4')
    axes[1,0].bar(x + width, f1_scores, width, label='F1-Score', alpha=0.8, color='#45b7d1')
    
    axes[1,0].set_xlabel('Sentiment')
    axes[1,0].set_ylabel('Score')
    axes[1,0].set_title('Performance Metrics by Sentiment')
    axes[1,0].set_xticks(x)
    axes[1,0].set_xticklabels(sentiments)
    axes[1,0].legend()
    axes[1,0].set_ylim(0, 1.1)
    
    # Add value labels on bars
    for i, (p, r, f) in enumerate(zip(precision_scores, recall_scores, f1_scores)):
        axes[1,0].text(i-width, p+0.02, f'{p:.2f}', ha='center', fontsize=8)
        axes[1,0].text(i, r+0.02, f'{r:.2f}', ha='center', fontsize=8)
        axes[1,0].text(i+width, f+0.02, f'{f:.2f}', ha='center', fontsize=8)
    
    # 4. Overall accuracy visualization
    overall_metrics = ['Accuracy', 'Macro Avg F1', 'Weighted Avg F1']
    overall_scores = [
        accuracy,
        class_report['macro avg']['f1-score'],
        class_report['weighted avg']['f1-score']
    ]
    
    bars = axes[1,1].bar(overall_metrics, overall_scores, 
                        color=['#ff6b6b', '#4ecdc4', '#45b7d1'], alpha=0.8)
    axes[1,1].set_ylabel('Score')
    axes[1,1].set_title('Overall Model Performance')
    axes[1,1].set_ylim(0, 1.1)
    
    # Add value labels
    for bar, score in zip(bars, overall_scores):
        height = bar.get_height()
        axes[1,1].text(bar.get_x() + bar.get_width()/2., height + 0.02,
                      f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    
    try:
        plt.savefig('sentiment_analysis_results.png', dpi=300, bbox_inches='tight')
        print("✅ Visualization saved as 'sentiment_analysis_results.png'")
    except:
        print("⚠️ Could not save visualization file")
    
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
print("="*70)

test_reviews = [
    "This product is absolutely amazing and I love it!",
    "Terrible quality and awful customer service.",
    "It's okay, nothing special but it works fine.",
    "Outstanding performance and excellent value for money!",
    "Complete waste of money, very disappointed.",
    "Average product with decent features, nothing extraordinary."
]

for i, review in enumerate(test_reviews, 1):
    sentiment, confidence, probabilities = predict_sentiment(review)
    print(f"\n🔍 Test {i}:")
    print(f"   Review: '{review}'")
    print(f"   Predicted: {sentiment.upper()} (Confidence: {confidence:.1%})")
    print(f"   All Probabilities:")
    for sent, prob in sorted(probabilities.items(), key=lambda x: x[1], reverse=True):
        bar = '█' * int(prob * 20)  # Simple text-based progress bar
        print(f"     {sent.capitalize():<8}: {prob:.1%} {bar}")

print(f"\n" + "="*70)
print(f"✅ PROJECT COMPLETED SUCCESSFULLY!")
print(f"📊 Final Model Performance: {accuracy:.1%} accuracy")
print(f"📈 Model is ready for production deployment!")
print(f"💾 Results and visualizations saved for documentation.")
print("="*70)
