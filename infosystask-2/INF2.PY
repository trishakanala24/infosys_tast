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
nltk.download('omw-1.4', quiet=True)

sia = SentimentIntensityAnalyzer()
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def fetch_news(api_key, query='technology', page_size=80):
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

# Plot sentiment distribution
def plot_sentiment_distribution(df):
    df['sentiment_label'].value_counts().plot(kind='bar', color=['green', 'grey', 'red'])
    plt.title('Sentiment Distribution')
    plt.ylabel('Number of Articles')
    plt.savefig('sentiment_distribution.png')
    plt.show()
    plt.close()

# Plot top words bar chart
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
    plt.close()


def plot_wordcloud(df):
    text = ' '.join(df['cleaned_text'])
    wc = WordCloud(width=800, height=400, background_color='white').generate(text)
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')
    plt.title('Word Cloud')
    plt.savefig('wordcloud.png')
    plt.show()
    plt.close()


def plot_sentiment(df):
    if 'publishedAt' in df.columns:
        df['date'] = pd.to_datetime(df['publishedAt']).dt.date
    else:
        df['date'] = pd.Timestamp.now().date()
    trend = df.groupby('date')['sentiment_score'].mean()
    trend.plot(marker='o')
    plt.title('Average Sentiment Score Over Time')
    plt.xlabel('Date')
    plt.ylabel('Average Compound Sentiment')
    plt.tight_layout()
    plt.savefig('sentiment_trend.png')
    plt.show()
    plt.close()


def post_via_webhook(summary_text):
    webhook_url = os.getenv('SLACK_WEBHOOK_URL',
                            'Yours_Slack_webhook_url')
    payload = {"text": summary_text}
    resp = requests.post(webhook_url, json=payload)
    if resp.status_code != 200:
        print(f"Error posting to Slack webhook: {resp.status_code}, {resp.text}")
    else:
        print("Summary posted via webhook")

def main():
    api_key = os.getenv('NEWS_API_KEY', 'your_key')
    articles = fetch_news(api_key)
    if not articles:
        print('No news fetched.')
        return

    rows = []
    for art in articles:
        title = art.get('title') or ""
        desc = art.get('description') or ""
        cleaned = preprocess_text(f"{title}. {desc}")
        score = analyze_sentiment(f"{title}. {desc}")
        if score >= 0.05:
            label = 'Positive'
        elif score <= -0.05:
            label = 'Negative'
        else:
            label = 'Neutral'
        rows.append({
            'title': title,
            'cleaned_text': cleaned,
            'sentiment_score': score,
            'sentiment_label': label,
            'url': art.get('url', ''),
            'publishedAt': art.get('publishedAt', '')
        })

    df = pd.DataFrame(rows)

    df[['title','cleaned_text','sentiment_score','sentiment_label','url']].to_csv('news_sentiment_results.csv', index=False)

    sentiment_summary = df['sentiment_label'].value_counts()
    plot_sentiment_distribution(df)
    plot_top_words(df)
   
    plot_wordcloud(df)
    print(f"✓ Analyzed {len(df)} articles")
    print(f"\nSentiment Summary:\n{df['sentiment_label'].value_counts()}")
    print("\n✓ All visualizations saved!")

    summary_text = (
        f"*News Sentiment Report*\n"
        f"Total Articles: {len(df)}\n"
        f"Positive: {sentiment_summary.get('Positive', 0)} | "
        f"Neutral: {sentiment_summary.get('Neutral', 0)} | "
        f"Negative: {sentiment_summary.get('Negative', 0)}"
    )

    post_via_webhook(summary_text)
   

if __name__ == '__main__':
    main()
