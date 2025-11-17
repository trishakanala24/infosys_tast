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
from prophet import Prophet
from typing import Optional

# Download necessary NLTK data
nltk.download('vader_lexicon', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('omw-1.4', quiet=True)

# Initialize tools
sia = SentimentIntensityAnalyzer()
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# Fetch news articles
def fetch_news(api_key: str, query: str = 'technology', page_size: int = 80) -> list[dict]:
    url = "https://newsapi.org/v2/everything"
    params = {'q': query, 'language': 'en', 'apiKey': api_key, 'pageSize': page_size}
    response = requests.get(url, params=params)
    data = response.json()
    if data.get('status') != 'ok':
        print(f"Error: {data.get('message')}")
        return []
    return data.get('articles', [])

# Text preprocessing
def preprocess_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    tokens = nltk.word_tokenize(text)
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w.isalpha() and w not in stop_words]
    return ' '.join(tokens)

# Sentiment analysis
def analyze_sentiment(text: str) -> float:
    return sia.polarity_scores(text)['compound']

# Visualization functions
def plot_sentiment_distribution(df: pd.DataFrame) -> None:
    df['sentiment_label'].value_counts().plot(kind='bar', color=['green', 'grey', 'red'])
    plt.title('Sentiment Distribution')
    plt.ylabel('Number of Articles')
    plt.savefig('sentiment_distribution.png')
    plt.show()
    plt.close()

def plot_top_words(df: pd.DataFrame, n: int = 20) -> None:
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

def plot_wordcloud(df: pd.DataFrame) -> None:
    text = ' '.join(df['cleaned_text'])
    wc = WordCloud(width=800, height=400, background_color='white').generate(text)
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')
    plt.title('Word Cloud')
    plt.savefig('wordcloud.png')
    plt.show()
    plt.close()



# Detect significant sentiment shift
def detect_sentiment_shift(df: pd.DataFrame, window_days: int = 3, threshold: float = 0.25) -> Optional[str]:
    df['date'] = pd.to_datetime(df['publishedAt']).dt.date
    max_date = df['date'].max()
    recent = df[df['date'] >= (max_date - pd.Timedelta(days=window_days))]
    earlier = df[df['date'] < (max_date - pd.Timedelta(days=window_days))]
    if not earlier.empty and not recent.empty:
        recent_avg = recent['sentiment_score'].mean()
        earlier_avg = earlier['sentiment_score'].mean()
        if abs(recent_avg - earlier_avg) > threshold:
            direction = "upward" if recent_avg > earlier_avg else "downward"
            return f"Sentiment shift detected: {direction} trend ({earlier_avg:.2f} ➔ {recent_avg:.2f})"
    return None

# Detect keyword surges
def detect_keyword_surge(df: pd.DataFrame, keywords: list[str], baseline: int = 5) -> list[str]:
    surge_msgs = []
    all_titles = ' '.join(df['title']).lower()
    for kw in keywords:
        count = all_titles.count(kw.lower())
        if count > baseline:
            surge_msgs.append(f"Keyword surge detected: '{kw}' appeared {count} times.")
    return surge_msgs

# Post to Slack webhook
def post_via_webhook(summary_text: str) -> None:
    webhook_url = os.getenv('SLACK_WEBHOOK_URL', 'your_key')
    payload = {"text": summary_text}
    resp = requests.post(webhook_url, json=payload)
    if resp.status_code != 200:
        print(f"Error posting to Slack webhook: {resp.status_code}, {resp.text}")
    else:
        print("Summary posted via webhook")

# Prophet trend forecasting and anomaly detection
def prophet_trend_and_alerts(df: pd.DataFrame, forecast_days: int = 3, anomaly_threshold: float = 0.2) -> list[str]:
    df_prophet = df[['date', 'sentiment_score']].groupby('date').mean().reset_index()
    df_prophet = df_prophet.rename(columns={'date': 'ds', 'sentiment_score': 'y'})
    m = Prophet(daily_seasonality=True)
    m.fit(df_prophet)
    future = m.make_future_dataframe(periods=forecast_days)
    forecast = m.predict(future)

    alerts = []
    recent = forecast[['ds', 'yhat']].tail(forecast_days)
    for _, row in recent.iterrows():
        actual_value = df_prophet.loc[df_prophet['ds'] == row['ds'], 'y'].values
        if len(actual_value) > 0:
            actual = actual_value[0]
            if abs(actual - row['yhat']) > anomaly_threshold:
                alerts.append(f"Forecast anomaly on {row['ds'].date()}: Actual={actual:.2f}, Predicted={row['yhat']:.2f}")

    m.plot(forecast)
    plt.title('Prophet Forecast of Sentiment')
    plt.savefig('prophet_sentiment_forecast.png')
    plt.show()
    plt.close()

    return alerts

# Main process
def main() -> None:
    api_key = os.getenv('NEWS_API_KEY', '6db0eb2a1f3b4362aea6c1e175ada91a')
    articles = fetch_news(api_key)
    if not articles:
        print('No news fetched.')
        return

    # Process articles
    rows = []
    for art in articles:
        title = art.get('title') or ""
        desc = art.get('description') or ""
        cleaned = preprocess_text(f"{title}. {desc}")
        score = analyze_sentiment(f"{title}. {desc}")
        label = 'Positive' if score >= 0.05 else 'Negative' if score <= -0.05 else 'Neutral'
        publishedAt = art.get('publishedAt')
        rows.append({
            'title': title,
            'cleaned_text': cleaned,
            'sentiment_score': score,
            'sentiment_label': label,
            'url': art.get('url', ''),
            'publishedAt': publishedAt
        })

    df = pd.DataFrame(rows)
    if 'publishedAt' in df.columns:
        df['date'] = pd.to_datetime(df['publishedAt']).dt.date
    else:
        df['date'] = pd.Timestamp.now().date()

    # Save & plot
    df[['title','cleaned_text','sentiment_score','sentiment_label','url']].to_csv('news_sentiment_results.csv', index=False)
    plot_sentiment_distribution(df)
    plot_top_words(df)
    plot_wordcloud(df)
   

    # Trend forecasting & anomaly detection
    if len(df['date'].unique()) > 7:
        forecast_alerts = prophet_trend_and_alerts(df, forecast_days=3, anomaly_threshold=0.2)
    else:
        forecast_alerts = ["Insufficient data for trend forecast."]

    # Existing alerts
    alerts = []
    shift_alert = detect_sentiment_shift(df, window_days=3, threshold=0.25)
    if shift_alert:
        alerts.append(shift_alert)
    surge_alerts = detect_keyword_surge(df, keywords=['AI', 'hack', 'breach', 'privacy'], baseline=3)
    alerts.extend(surge_alerts)
    alerts.extend(forecast_alerts)

    # Slack report
    sentiment_counts = df['sentiment_label'].value_counts()
    summary_text = (
        f"*News Sentiment Report*\n"
        f"Total Articles: {len(df)}\n"
        f"Positive: {sentiment_counts.get('Positive',0)} | "
        f"Neutral: {sentiment_counts.get('Neutral',0)} | "
        f"Negative: {sentiment_counts.get('Negative',0)}\n\n"
        + ("\n".join(f"ALERT: {a}" for a in alerts) if alerts else "")
    )

    post_via_webhook(summary_text)

if __name__ == '__main__':
    main()
