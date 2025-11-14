import requests
import pandas as pd
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import re
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from collections import Counter
import os

nltk.download('vader_lexicon', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('omw-1.4', quiet=True)

sia = SentimentIntensityAnalyzer()
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def fetch_news(api_key, query='technology', page_size=30):
    url = "https://newsapi.org/v2/everything"
    params = {'q': query, 'language': 'en', 'apiKey': api_key, 'pageSize': page_size}
    response = requests.get(url, params=params)
    data = response.json()
    if data.get('status') != 'ok':
        print(f"Error: {data.get('message')}")
        return []
    return data.get('articles', [])

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    tokens = nltk.word_tokenize(text)
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w.isalpha() and w not in stop_words]
    return ' '.join(tokens)

def analyze_sentiment(text):
    return sia.polarity_scores(text)['compound']

def plot_sentiment_distribution(df):
    df['sentiment_label'].value_counts().plot(kind='bar', color=['green','grey','red'])
    plt.title('Sentiment Distribution')
    plt.ylabel('Number of Articles')
    plt.savefig('sentiment_distribution.png')
    plt.show()

def plot_top_words(df, n=20):
    all_words = ' '.join(df['cleaned_text']).split()
    common = Counter(all_words).most_common(n)
    words, counts = zip(*common)
    plt.bar(words, counts)
    plt.xticks(rotation=45, ha='right')
    plt.title(f'Top {n} Words')
    plt.tight_layout()
    plt.savefig('top_20_words.png')
    plt.show()

def plot_wordcloud(df):
    text = ' '.join(df['cleaned_text'])
    wc = WordCloud(width=800, height=400, background_color='white').generate(text)
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')
    plt.title('Word Cloud')
    plt.savefig('wordcloud.png')
    plt.show()

def main():
    api_key = os.getenv('NEWS_API_KEY', '6db0eb2a1f3b4362aea6c1e175ada91a')  # replace with actual key or set environment variable
    articles = fetch_news(api_key)
    if not articles:
        print('No news fetched.')
        return

    rows = []
    for art in articles:
        title = art.get('title') or ""
        desc = art.get('description') or ""
        combined = f"{title}. {desc}"
        cleaned = preprocess_text(combined)
        score = analyze_sentiment(combined)
        if score >= 0.05:
            label = 'Positive'
        elif score <= -0.05:
            label = 'Negative'
        else:
            label = 'Neutral'
        rows.append({
            'title': title,
            'description': desc,
            'cleaned_text': cleaned,
            'sentiment_score': score,
            'sentiment_label': label,
            'url': art.get('url','')
        })

    df = pd.DataFrame(rows)
    df.to_csv('news_sentiment_results.csv', index=False)
    print("✓ Saved results to news_sentiment_results.csv")
    print(f"✓ Analyzed {len(df)} articles")
    print(f"\nSentiment Summary:\n{df['sentiment_label'].value_counts()}")

    plot_sentiment_distribution(df)
    plot_top_words(df)
    print("\n✓ All visualizations saved!")

if __name__ == '__main__':
    main()
