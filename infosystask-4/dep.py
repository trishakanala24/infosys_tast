import streamlit as st
import pandas as pd
import requests
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
from collections import Counter
import re
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import base64
import json
import datetime as dt
from io import BytesIO

HAS_PROPHET = False

try:
    from prophet import Prophet
    HAS_PROPHET = True
except ImportError:
    print("Prophet not installed. Trend forecasting disabled.")

# NLTK downloads if needed
try: nltk.data.find('tokenizers/punkt')
except LookupError: nltk.download('punkt')
try: nltk.data.find('corpora/stopwords')
except LookupError: nltk.download('stopwords')
try: nltk.data.find('corpora/wordnet')
except LookupError: nltk.download('wordnet')
try: nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError: nltk.download('vader_lexicon')
try: nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError: nltk.download('averaged_perceptron_tagger')

sia = SentimentIntensityAnalyzer()
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()
from nltk.corpus import wordnet
wordnet.ensure_loaded()

def fetch_news(apikey, query, pagesize=30):
    url = "https://newsapi.org/v2/everything"
    params = {'q': query, 'language': 'en', 'apiKey': apikey, 'pageSize': pagesize}
    response = requests.get(url, params=params)
    data = response.json()
    if data.get('status') != 'ok':
        st.error(f"NewsAPI error: {data.get('message')}")
        return []
    return data.get('articles', [])

def preprocess_text(text):
    if not isinstance(text, str): return ''
    text = re.sub(r'http\S+|www\S+', '', text.lower())
    text = re.sub(r'[^\w\s]', '', text)
    tokens = nltk.word_tokenize(text)
    lemmatized = []
    for w in tokens:
        if not w.isalpha() or w in stop_words or len(w)<2: continue
        lemma = lemmatizer.lemmatize(w)
        if lemma == w:
            lemma = lemmatizer.lemmatize(w, pos='v')
        lemmatized.append(lemma)
    return ' '.join(lemmatized)

def analyze_sentiment(text):
    return sia.polarity_scores(text)['compound']

def label_sentiment(score):
    if score > 0.05: return 'Positive'
    elif score < -0.05: return 'Negative'
    else: return 'Neutral'

def plot_sentiment_distribution(df):
    fig, ax = plt.subplots()
    df['sentiment_label'].value_counts().plot(kind='bar', color=['green','grey','red'], ax=ax)
    ax.set_title("Sentiment Distribution")
    ax.set_ylabel("Number of Articles")
    plt.xticks(rotation=0)
    return fig

def plot_top_words(df, n=20):
    all_words = ' '.join(df['cleaned_text']).split()
    common = Counter(all_words).most_common(n)
    words, counts = zip(*common) if common else ([], [])
    
    # Create an interactive bar chart with Plotly
    fig = px.bar(
        x=words, 
        y=counts,
        labels={'x': 'Words', 'y': 'Frequency'},
        title=f'Top {n} Most Common Words',
        color=counts,
        color_continuous_scale='Blues'
    )
    fig.update_layout(
        xaxis_tickangle=-45,
        showlegend=False,
        coloraxis_showscale=False
    )
    return fig

def analyze_emotions(text):
    # Simple emotion analysis based on word lists
    emotions = {
        'joy': ['happy', 'joy', 'excited', 'great', 'wonderful', 'amazing', 'good', 'best'],
        'sadness': ['sad', 'bad', 'terrible', 'worst', 'cry', 'unhappy', 'depressed'],
        'anger': ['angry', 'mad', 'furious', 'outrage', 'rage', 'annoyed'],
        'fear': ['fear', 'scared', 'afraid', 'terrified', 'worried', 'anxious'],
        'surprise': ['surprise', 'shock', 'amazed', 'unexpected', 'wow']
    }
    
    text_lower = text.lower()
    emotion_scores = {emotion: sum(word in text_lower for word in words) 
                     for emotion, words in emotions.items()}
    
    # Normalize scores
    total = sum(emotion_scores.values()) or 1
    return {k: v/total for k, v in emotion_scores.items()}

def plot_interactive_wordcloud(df):
    text = ' '.join(df['cleaned_text'])
    if not text.strip():
        # Return empty figure if no text
        fig = go.Figure()
        fig.update_layout(
            title='Word Cloud of Article Content',
            title_x=0.5,
            xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
            yaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
            margin=dict(l=0, r=0, t=40, b=0),
            height=450
        )
        return fig
    
    wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text)
    
    # Create an interactive plotly figure
    fig = go.Figure()
    fig.add_trace(go.Image(z=wordcloud.to_array()))
    fig.update_layout(
        title='Word Cloud of Article Content',
        title_x=0.5,
        xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
        yaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
        margin=dict(l=0, r=0, t=40, b=0),
        height=450
    )
    return fig

class DateTimeEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (dt.date, dt.datetime)):
            return obj.isoformat()
        return super().default(obj)

st.set_page_config(page_title="News Sentiment Dashboard", layout="wide")

st.title("📰 News Sentiment Analysis Dashboard")

with st.sidebar:
    st.header("🔍 Search Settings")
    api_key = st.text_input("NewsAPI Key", type="password")
    webhook_url = st.text_input("Slack Webhook URL (optional)", type="password")
    st.markdown("---")
    query = st.text_input("Search Query", "Artificial Intelligence")
    pagesize = st.slider("Number of Articles", 10, 100, 30)
    run_btn = st.button("🚀 Run Analysis", type="primary", use_container_width=True)

    if run_btn and not api_key:
        st.error("Please enter a valid NewsAPI key")
        st.stop()

# Initialize session state for filters
if 'df' not in st.session_state:
    st.session_state.df = None
if 'filtered_df' not in st.session_state:
    st.session_state.filtered_df = None

if run_btn and api_key:
    with st.spinner("📡 Fetching news articles..."):
        articles = fetch_news(api_key, query, pagesize)

    if articles:
        rows = []
        with st.spinner("🔍 Analyzing sentiment..."):
            for art in articles:
                title = art.get("title") or ""
                desc = art.get("description") or ""
                url = art.get("url") or ""
                publishedAt = art.get("publishedAt") or ""
                source = art.get("source", {}).get("name", "") if art.get("source") else ""
                combined_text = f"{title}. {desc}"
                cleaned = preprocess_text(combined_text)
                score = analyze_sentiment(cleaned)
                label = label_sentiment(score)
                rows.append({
                    "title": title,
                    "description": desc,
                    "cleaned_text": cleaned,
                    "sentiment_score": score,
                    "sentiment_label": label,
                    "url": url,
                    "publishedAt": publishedAt,
                    "source": source
                })

        df = pd.DataFrame(rows)
      
        df['publishedAt'] = pd.to_datetime(df['publishedAt'], errors='coerce')
        df['date'] = df['publishedAt'].dt.date
        
       
        st.session_state.df = df
        st.session_state.filtered_df = df.copy()

# Use session state data if available
if st.session_state.df is not None:
    df = st.session_state.df
    filtered_df = st.session_state.filtered_df

    tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "📈 Analysis", "📰 Articles", "🔔 Alerts"])

    with tab1:
        st.header(f"📊 Analysis Results ({len(df)} articles)")
        sentiment_counts = df['sentiment_label'].value_counts()
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Positive Sentiment", f"{sentiment_counts.get('Positive', 0)} articles",
                      delta=f"{round(sentiment_counts.get('Positive', 0)/len(df)*100, 1)}%")
        with col2:
            st.metric("Neutral Sentiment", f"{sentiment_counts.get('Neutral', 0)} articles",
                      delta=f"{round(sentiment_counts.get('Neutral', 0)/len(df)*100, 1)}%")
        with col3:
            st.metric("Negative Sentiment", f"{sentiment_counts.get('Negative', 0)} articles",
                      delta=f"{round(sentiment_counts.get('Negative', 0)/len(df)*100, 1)}%")
        st.subheader("Sentiment Distribution")
        st.pyplot(plot_sentiment_distribution(df))

    with tab2:
        st.header("📈 Sentiment Analysis")
        
        # Emotion Analysis
        st.subheader("😊 Emotion Analysis")
        emotion_scores = pd.DataFrame([analyze_emotions(text) for text in df['cleaned_text']]).mean()
        fig_emotion = px.pie(
            values=emotion_scores,
            names=emotion_scores.index,
            title='Emotion Distribution',
            hole=0.4,
            color_discrete_sequence=px.colors.sequential.RdBu
        )
        st.plotly_chart(fig_emotion, use_container_width=True)
        
        # Word Cloud and Top Words side by side
        c1, c2 = st.columns([2, 1])
        with c1:
            st.subheader("Word Cloud")
            st.plotly_chart(plot_interactive_wordcloud(df), use_container_width=True)
        with c2:
            st.subheader("Top Words")
            st.plotly_chart(plot_top_words(df), use_container_width=True)
            
        # Sentiment Trend with more details - CORRECTED VERSION
        st.subheader("📈 Sentiment Trend Over Time")
        try:
            df_daily = df.groupby('date').agg({
                'sentiment_score': ['mean', 'count']
            }).reset_index()
            df_daily.columns = ['date', 'avg_sentiment', 'article_count']
            
            # Create figure with secondary y-axis
            fig = go.Figure()
            
            # Add sentiment line
            fig.add_trace(
                go.Scatter(
                    x=df_daily['date'],
                    y=df_daily['avg_sentiment'],
                    name='Avg. Sentiment',
                    line=dict(color='#1f77b4')
                )
            )
            
            # Add article count as bars
            fig.add_trace(
                go.Bar(
                    x=df_daily['date'],
                    y=df_daily['article_count'],
                    name='Article Count',
                    yaxis='y2',
                    opacity=0.2
                )
            )
            
            # Update layout - CORRECTED PROPERTIES
            fig.update_layout(
                xaxis_title='Date',
                yaxis=dict(
                    title='Sentiment Score',
                    title_font=dict(color='#1f77b4'),
                    tickfont=dict(color='#1f77b4')
                ),
                yaxis2=dict(
                    title='Number of Articles',
                    title_font=dict(color='#ff7f0e'),
                    tickfont=dict(color='#ff7f0e'),
                    anchor='x',
                    overlaying='y',
                    side='right'
                ),
                legend=dict(orientation='h', y=1.1)
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"Error displaying trend: {str(e)}")
            
        # Source Analysis
        if 'source' in df.columns and df['source'].notna().any():
            st.subheader("📰 Source Analysis")
            source_counts = df['source'].value_counts().reset_index()
            source_counts.columns = ['Source', 'Count']
            
            # Get sentiment by source
            source_sentiment = df.groupby('source')['sentiment_score'].mean().reset_index()
            source_sentiment.columns = ['Source', 'Avg_Sentiment']
            
            # Merge counts and sentiment
            source_analysis = pd.merge(source_counts, source_sentiment, on='Source')
            
            # Create a bar chart with color-coded sentiment
            fig = px.bar(
                source_analysis.head(10),  # Top 10 sources
                x='Source',
                y='Count',
                color='Avg_Sentiment',
                color_continuous_scale='RdYlGn',
                title='Top News Sources by Article Count and Sentiment',
                labels={'Count': 'Number of Articles', 'Avg_Sentiment': 'Avg. Sentiment'}
            )
            
            fig.update_layout(
                xaxis_tickangle=-45,
                height=500,
                coloraxis_colorbar=dict(title='Sentiment')
            )
            st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.header("📰 Articles Overview")
        
        
        with st.container():
            # Sentiment filter with radio buttons
            sentiment_filter = st.radio(
                "Filter by Sentiment",
                options=['All', 'Positive', 'Neutral', 'Negative'],
                index=0,
                horizontal=True,
                key="sentiment_filter"
            )

            # Apply sentiment filter immediately
            temp_filtered_df = df.copy()
            if sentiment_filter != 'All':
                temp_filtered_df = temp_filtered_df[temp_filtered_df['sentiment_label'] == sentiment_filter]

            # Date range filter
            if not temp_filtered_df.empty and temp_filtered_df['date'].notna().any():
                min_date = temp_filtered_df['date'].min()
                max_date = temp_filtered_df['date'].max()
                
                date_col1, date_col2 = st.columns(2)
                with date_col1:
                    start_date = st.date_input(
                        "Start Date", 
                        value=min_date, 
                        min_value=min_date, 
                        max_value=max_date,
                        key="start_date"
                    )
                with date_col2:
                    end_date = st.date_input(
                        "End Date", 
                        value=max_date, 
                        min_value=min_date, 
                        max_value=max_date,
                        key="end_date"
                    )
                
                if start_date and end_date:
                    if start_date > end_date:
                        st.error("Start date cannot be after end date")
                    else:
                        temp_filtered_df = temp_filtered_df[
                            (temp_filtered_df['date'] >= start_date) & 
                            (temp_filtered_df['date'] <= end_date)
                        ]
            else:
                st.warning("No articles available to filter by date range.")

            # Search box filter
            search_text = st.text_input(
                "Search in titles and descriptions",
                key="search_text"
            )
            if search_text:
                mask = (
                    temp_filtered_df['title'].str.contains(search_text, case=False, na=False) |
                    temp_filtered_df['description'].str.contains(search_text, case=False, na=False)
                )
                temp_filtered_df = temp_filtered_df[mask]

            # Sentiment score slider
            if not temp_filtered_df.empty and len(temp_filtered_df) > 0:
                min_score = float(temp_filtered_df['sentiment_score'].min())
                max_score = float(temp_filtered_df['sentiment_score'].max())
                
                if min_score != max_score:
                    score_range = st.slider(
                        "Sentiment Score Range", 
                        min_value=min_score, 
                        max_value=max_score,
                        value=(min_score, max_score),
                        key="score_range"
                    )
                    temp_filtered_df = temp_filtered_df[
                        (temp_filtered_df['sentiment_score'] >= score_range[0]) &
                        (temp_filtered_df['sentiment_score'] <= score_range[1])
                    ]
                else:
                    st.info("All articles have the same sentiment score in the current filter")

        # Update the filtered dataframe in session state
        st.session_state.filtered_df = temp_filtered_df
        filtered_df = st.session_state.filtered_df

        st.write(f"### Showing {len(filtered_df)} articles after filters")

        # Download filtered CSV
        if not filtered_df.empty:
            csv = filtered_df.to_csv(index=False)
            st.download_button(
                label="Download Filtered Articles CSV", 
                data=csv, 
                file_name="filtered_articles.csv", 
                mime="text/csv"
            )

        if filtered_df.empty:
            st.warning("No articles match the selected filters.")
        else:
            # Sort options
            sort_option = st.selectbox(
                "Sort by:",
                ["Published Date (Newest First)", "Published Date (Oldest First)", "Sentiment Score (High to Low)", "Sentiment Score (Low to High)"],
                key="sort_option"
            )
            
            # Apply sorting
            sorted_df = filtered_df.copy()
            if sort_option == "Published Date (Newest First)":
                sorted_df = sorted_df.sort_values('publishedAt', ascending=False)
            elif sort_option == "Published Date (Oldest First)":
                sorted_df = sorted_df.sort_values('publishedAt', ascending=True)
            elif sort_option == "Sentiment Score (High to Low)":
                sorted_df = sorted_df.sort_values('sentiment_score', ascending=False)
            elif sort_option == "Sentiment Score (Low to High)":
                sorted_df = sorted_df.sort_values('sentiment_score', ascending=True)

            # Display articles
            for _, row in sorted_df.iterrows():
                with st.expander(f"{row['title']} - {row['sentiment_label']} ({row['sentiment_score']:.2f})"):
                    col1, col2 = st.columns([1, 3])
                    with col1:
                        if row['sentiment_label'] == 'Positive':
                            st.success(f"😊 {row['sentiment_label']} ({row['sentiment_score']:.2f})")
                        elif row['sentiment_label'] == 'Negative':
                            st.error(f"😟 {row['sentiment_label']} ({row['sentiment_score']:.2f})")
                        else:
                            st.info(f"😐 {row['sentiment_label']} ({row['sentiment_score']:.2f})")
                        
                        if pd.notnull(row['publishedAt']):
                            try:
                                date_fmt = row['publishedAt'].strftime('%b %d, %Y %H:%M')
                                st.caption(f"📅 {date_fmt}")
                            except:
                                pass
                            
                        if row.get('source'):
                            st.caption(f"📰 Source: {row['source']}")
                            
                    with col2:
                        st.write(row['description'] if row['description'] else "No description available")
                        if row['url']:
                            st.markdown(f"[🔗 Read full article]({row['url']})", unsafe_allow_html=True)
                    st.markdown("---")

    with tab4:
        st.header("🔔 Alerts & Insights")
        
        # Sentiment Shift Detection
        with st.expander("🔍 Sentiment Shift Analysis"):
            try:
                if len(df) >= 2:
                    first_half = df.iloc[:len(df)//2]
                    second_half = df.iloc[len(df)//2:]
                    
                    first_avg = first_half['sentiment_score'].mean()
                    second_avg = second_half['sentiment_score'].mean()
                    
                    if abs(second_avg - first_avg) > 0.2:  # Threshold for significant shift
                        direction = "improving" if second_avg > first_avg else "declining"
                        st.warning(f"⚠️ Sentiment is {direction} in recent articles")
                    else:
                        st.info("No significant sentiment shift detected.")
                        
                    # Show mini trend chart
                    trend_data = df.groupby('date')['sentiment_score'].mean().reset_index()
                    if not trend_data.empty:
                        trend_fig = px.line(
                            trend_data,
                            x='date',
                            y='sentiment_score',
                            title='Sentiment Trend Over Time',
                            markers=True
                        )
                        if len(df) > 1:
                            trend_fig.add_vline(
                                x=df['date'].iloc[len(df)//2],
                                line_dash="dash",
                                line_color="red",
                                annotation_text="Analysis Split"
                            )
                        st.plotly_chart(trend_fig, use_container_width=True)
                else:
                    st.info("Not enough data to detect sentiment shifts.")
            except Exception as e:
                st.error(f"Error in sentiment shift analysis: {str(e)}")
        
        # Keyword Analysis
        with st.expander("🔑 Keyword Analysis"):
            st.subheader("Top Keywords")
            all_text = ' '.join(df['cleaned_text']).lower()
            
            # Get top keywords automatically
            all_words = all_text.split()
            word_freq = Counter(all_words)
            top_keywords = [word for word, count in word_freq.most_common(20) if len(word) > 2]
            
            keywords = st.multiselect(
                'Track specific keywords:',
                options=top_keywords,
                default=top_keywords[:3] if top_keywords else [],
                key="keywords"
            )
            
            if keywords:
                keyword_counts = {kw: all_text.count(kw) for kw in keywords}
                kw_fig = px.bar(
                    x=list(keyword_counts.keys()),
                    y=list(keyword_counts.values()),
                    title='Keyword Frequency',
                    labels={'x': 'Keyword', 'y': 'Count'}
                )
                st.plotly_chart(kw_fig, use_container_width=True)
                
                # Show articles containing selected keywords
                selected_kw = st.selectbox('Show articles containing:', [''] + keywords, key="selected_kw")
                if selected_kw:
                    matching_articles = df[df['cleaned_text'].str.contains(selected_kw, case=False, na=False)]
                    st.write(f"Found {len(matching_articles)} articles containing '{selected_kw}':")
                    for _, row in matching_articles.head(5).iterrows():
                        with st.expander(f"{row['title']} - {row['sentiment_label']}"):
                            st.write(row['description'] if row['description'] else "No description")
                            st.markdown(f"[Read more]({row['url']})")
        
        # Export Options
        with st.expander("📤 Export Options"):
            st.subheader("Export Analysis")
            col1, col2 = st.columns(2)
            
            with col1:
                # CSV Export
                csv = df.to_csv(index=False)
                st.download_button(
                    label="💾 Download CSV",
                    data=csv,
                    file_name=f"news_analysis_{dt.datetime.now().strftime('%Y%m%d')}.csv",
                    mime="text/csv"
                )
                
                # JSON Export
                json_data = df.to_dict('records')
                st.download_button(
                    label="📄 Download JSON",
                    data=json.dumps(json_data, indent=2, cls=DateTimeEncoder),
                    file_name=f"news_analysis_{dt.datetime.now().strftime('%Y%m%d')}.json",
                    mime="application/json"
                )
            
            with col2:
                # Save Visualizations
                if st.button("🖼️ Save Visualizations"):
                    import os
                    os.makedirs("exports", exist_ok=True)
                    
                    try:
                        # Save word cloud
                        wc_fig = plot_interactive_wordcloud(df)
                        wc_fig.write_image("exports/wordcloud.png")
                        
                        # Save sentiment distribution
                        fig = plot_sentiment_distribution(df)
                        fig.savefig("exports/sentiment_distribution.png", bbox_inches='tight')
                        
                        st.success("Visualizations saved to 'exports/' folder")
                        st.balloons()
                    except Exception as e:
                        st.error(f"Error saving visualizations: {str(e)}")
            
            # Share to Slack
            if webhook_url:
                st.markdown("---")
                st.subheader("Share to Slack")
                if st.button("📤 Send Summary to Slack"):
                    with st.spinner("Sending to Slack..."):
                        try:
                            summary = f"📰 *News Analysis Summary*\n"
                            summary += f"🔍 *Query*: {query}\n"
                            summary += f"📅 *Date*: {dt.datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
                            summary += f"📊 *Total Articles*: {len(df)}\n\n"
                            
                            # Add sentiment summary
                            sentiment_counts = df['sentiment_label'].value_counts()
                            for sentiment, count in sentiment_counts.items():
                                percentage = round(count/len(df)*100, 1)
                                summary += f"• {sentiment}: {count} articles ({percentage}%)\n"
                            
                            # Add top keywords
                            all_words = ' '.join(df['cleaned_text']).split()
                            top_keywords = Counter(all_words).most_common(5)
                            summary += "\n🔑 *Top Keywords*:\n"
                            for word, count in top_keywords:
                                summary += f"• {word} ({count})\n"
                            
                            # Send to Slack
                            payload = {
                                "text": summary,
                                "username": "News Analysis Bot",
                                "icon_emoji": ":newspaper:"
                            }
                            response = requests.post(webhook_url, json=payload)
                            
                            if response.status_code == 200:
                                st.success("✅ Summary sent to Slack!")
                            else:
                                st.error(f"Failed to send to Slack: {response.text}")
                                
                        except Exception as e:
                            st.error(f"Error sending to Slack: {str(e)}")

else:
    st.info("Enter your API key and query, then click 'Run Analysis' from the sidebar.")