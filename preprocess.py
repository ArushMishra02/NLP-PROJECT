import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = re.sub(r'http\S+|@\w+|#\w+', '', text.lower())
    tokens = word_tokenize(text)
    return ' '.join(word for word in tokens if word not in stop_words)

def lemmatize_text(text):
    return ' '.join(lemmatizer.lemmatize(word) for word in text.split())
