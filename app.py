import streamlit as st
from textblob import TextBlob
import nltk
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import time
from datetime import datetime
import json
import os
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import seaborn as sns

# Page configuration
st.set_page_config(
    page_title="Sentiment Analyzer Pro",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Download NLTK resources
@st.cache_resource
def download_nltk_resources():
    nltk.download('punkt', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
    nltk.download('brown', quiet=True)
    nltk.download('vader_lexicon', quiet=True)
    return True

download_nltk_resources()

# Custom CSS
def load_css():
    st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #1E88E5;
        text-align: center;
        padding: 1rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
    }
    .metric-card {
        background: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    </style>
    """, unsafe_allow_html=True)

load_css()

# Initialize session state
if "history" not in st.session_state:
    st.session_state.history = []
if "user_profile" not in st.session_state:
    st.session_state.user_profile = {"name": "Guest", "analyses_count": 0}
if "advanced_mode" not in st.session_state:
    st.session_state.advanced_mode = False

# Header
st.markdown('<h1 class="main-header">📝 Sentiment Analyzer Pro</h1>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    
    # User Profile
    st.subheader("👤 User Profile")
    user_name = st.text_input("Your Name", value=st.session_state.user_profile["name"])
    if user_name != st.session_state.user_profile["name"]:
        st.session_state.user_profile["name"] = user_name
    
    st.metric("Total Analyses", st.session_state.user_profile["analyses_count"])
    
    # Analysis Settings
    st.subheader("🔧 Analysis Options")
    st.session_state.advanced_mode = st.checkbox("Advanced Mode", value=st.session_state.advanced_mode)
    
    confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.5)
    
    # Language Selection
    language = st.selectbox("Language", ["English", "Spanish", "French", "German"])
    
    # Clear History
    if st.button("🗑️ Clear History"):
        st.session_state.history = []
        st.success("History cleared!")

# Main content area with tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Analyze", "📈 Dashboard", "☁️ Word Cloud", "📚 Learning", "🎮 Entertainment"])

# Songs dictionaries (keeping your original songs)
positive_songs_dict = {
    "Happy Tune": "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-1.mp3",
    "Joyful Beat": "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-2.mp3",
    "Upbeat Vibes": "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-3.mp3"
}

negative_songs_dict = {
    "Sad Melody": "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-4.mp3",
    "Blue Note": "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-5.mp3",
    "Rainy Mood": "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-6.mp3"
}

neutral_songs_dict = {
    "Chill Beat": "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-7.mp3",
    "Calm Flow": "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-8.mp3",
    "Easy Listening": "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-9.mp3"
}

# Advanced sentiment analysis function
def advanced_sentiment_analysis(text):
    blob = TextBlob(text)
    
    # Basic sentiment
    polarity = blob.sentiment.polarity
    subjectivity = blob.sentiment.subjectivity
    
    # Emotion detection (simplified)
    emotions = {
        "joy": 0,
        "sadness": 0,
        "anger": 0,
        "fear": 0,
        "surprise": 0
    }
    
    # Simple keyword-based emotion detection
    joy_words = ["happy", "joy", "excited", "wonderful", "amazing", "great"]
    sad_words = ["sad", "depressed", "unhappy", "miserable", "terrible"]
    anger_words = ["angry", "furious", "mad", "irritated", "annoyed"]
    fear_words = ["scared", "afraid", "terrified", "anxious", "worried"]
    surprise_words = ["surprised", "amazed", "astonished", "shocked", "unexpected"]
    
    text_lower = text.lower()
    for word in joy_words:
        if word in text_lower:
            emotions["joy"] += 1
    for word in sad_words:
        if word in text_lower:
            emotions["sadness"] += 1
    for word in anger_words:
        if word in text_lower:
            emotions["anger"] += 1
    for word in fear_words:
        if word in text_lower:
            emotions["fear"] += 1
    for word in surprise_words:
        if word in text_lower:
            emotions["surprise"] += 1
    
    # Normalize emotions
    total_emotions = sum(emotions.values())
    if total_emotions > 0:
        emotions = {k: v/total_emotions for k, v in emotions.items()}
    
    return {
        "polarity": polarity,
        "subjectivity": subjectivity,
        "emotions": emotions,
        "word_count": len(text.split()),
        "noun_phrases": list(blob.noun_phrases)
    }

with tab1:
    st.header("Sentiment Analysis")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Input methods
        input_method = st.radio("Input Method", ["Text Area", "File Upload", "URL"])
        
        if input_method == "Text Area":
            user_input = st.text_area("Enter your text (one sentence per line):", height=200)
        elif input_method == "File Upload":
            uploaded_file = st.file_uploader("Choose a text file", type=['txt', 'csv'])
            if uploaded_file is not None:
                user_input = str(uploaded_file.read(), "utf-8")
            else:
                user_input = ""
        else:
            url = st.text_input("Enter URL to analyze")
            user_input = ""  # You would implement URL scraping here
    
    with col2:
        st.info("""
        💡 **Tips for better analysis:**
        - Write complete sentences
        - Be specific about your feelings
        - Use descriptive words
        - Separate different thoughts into different lines
        """)
    
    if st.button("🔍 Analyze Sentiment", type="primary"):
        if user_input.strip() == "":
            st.warning("Please enter at least one sentence!")
        else:
            with st.spinner("Analyzing sentiment..."):
                results = []
                lines = user_input.strip().split("\n")
                
                progress_bar = st.progress(0)
                for idx, sentence in enumerate(lines):
                    if sentence.strip():
                        if st.session_state.advanced_mode:
                            analysis = advanced_sentiment_analysis(sentence)
                            polarity = analysis["polarity"]
                            subjectivity = analysis["subjectivity"]
                        else:
                            blob = TextBlob(sentence)
                            polarity = blob.sentiment.polarity
                            subjectivity = blob.sentiment.subjectivity
                        
                        if polarity > 0.1:
                            sentiment = "POSITIVE 😃"
                            color = "green"
                        elif polarity < -0.1:
                            sentiment = "NEGATIVE 😢"
                            color = "red"
                        else:
                            sentiment = "NEUTRAL 😐"
                            color = "gray"
                        
                        result_dict = {
                            "Sentence": sentence,
                            "Sentiment": sentiment,
                            "Polarity": polarity,
                            "Subjectivity": subjectivity,
                            "Color": color,
                            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        }
                        
                        if st.session_state.advanced_mode and "analysis" in locals():
                            result_dict["Emotions"] = analysis["emotions"]
                            result_dict["Word Count"] = analysis["word_count"]
                        
                        results.append(result_dict)
                    
                    progress_bar.progress((idx + 1) / len(lines))
                
                st.session_state.history.extend(results)
                st.session_state.user_profile["analyses_count"] += len(results)
                
                # Display results with animation
                st.subheader("📊 Analysis Results")
                for i, res in enumerate(results, start=1):
                    with st.container():
                        col1, col2, col3 = st.columns([3, 1, 1])
                        with col1:
                            st.markdown(f"**{i}. {res['Sentence']}**")
                        with col2:
                            if res['Sentiment'].startswith("POSITIVE"):
                                st.success(res['Sentiment'])
                            elif res['Sentiment'].startswith("NEGATIVE"):
                                st.error(res['Sentiment'])
                            else:
                                st.info(res['Sentiment'])
                        with col3:
                            st.metric("Polarity", f"{res['Polarity']:.2f}")
                    
                    if st.session_state.advanced_mode and "Emotions" in res:
                        with st.expander(f"Advanced Analysis for Sentence {i}"):
                            col1, col2 = st.columns(2)
                            with col1:
                                st.metric("Subjectivity", f"{res['Subjectivity']:.2f}")
                                st.metric("Word Count", res['Word Count'])
                            with col2:
                                # Emotion chart
                                if res["Emotions"]:
                                    emotion_df = pd.DataFrame(list(res["Emotions"].items()), 
                                                            columns=['Emotion', 'Score'])
                                    fig = px.bar(emotion_df, x='Emotion', y='Score', 
                                               title="Emotion Distribution")
                                    st.plotly_chart(fig, use_container_width=True)
                
                # Overall statistics
                st.subheader("📈 Overall Statistics")
                col1, col2, col3, col4 = st.columns(4)
                
                history_df = pd.DataFrame(st.session_state.history)
                if not history_df.empty:
                    with col1:
                        avg_polarity = history_df["Polarity"].mean()
                        st.metric("Avg Polarity", f"{avg_polarity:.2f}")
                    with col2:
                        avg_subjectivity = history_df["Subjectivity"].mean()
                        st.metric("Avg Subjectivity", f"{avg_subjectivity:.2f}")
                    with col3:
                        positive_count = len(history_df[history_df["Polarity"] > 0.1])
                        st.metric("Positive", positive_count)
                    with col4:
                        negative_count = len(history_df[history_df["Polarity"] < -0.1])
                        st.metric("Negative", negative_count)
                
                # Mood gauge
                st.subheader("🌡️ Overall Mood Gauge")
                if not history_df.empty:
                    overall_polarity = history_df["Polarity"].mean()
                    gauge_value = (overall_polarity + 1) * 50
                    
                    fig = go.Figure(go.Indicator(
                        mode="gauge+number+delta",
                        value=gauge_value,
                        delta={'reference': 50},
                        number={'suffix': "%"},
                        gauge={
                            'axis': {'range': [0, 100]},
                            'bar': {'color': "darkblue"},
                            'steps': [
                                {'range': [0, 33], 'color': "lightgray"},
                                {'range': [33, 66], 'color': "gray"},
                                {'range': [66, 100], 'color': "lightgreen"}
                            ],
                            'threshold': {
                                'line': {'color': "red", 'width': 4},
                                'thickness': 0.75,
                                'value': 90
                            }
                        },
                        title={'text': "Overall Mood"}
                    ))
                    fig.update_layout(height=400)
                    st.plotly_chart(fig, use_container_width=True)
                
                # Recommendations and Entertainment
                if overall_polarity > 0.1:
                    overall_sentiment = "POSITIVE 😃"
                    suggestion = "Keep up the good vibes! Share your happiness, practice gratitude, or start a creative project."
                    game = "[Play Chrome Dino 🦖](https://chromedino.com/)"
                    songs_dict = positive_songs_dict
                    book_recommendation = "📖 'The Happiness Project' by Gretchen Rubin"
                elif overall_polarity < -0.1:
                    overall_sentiment = "NEGATIVE 😢"
                    suggestion = "Take a moment for self-care. Try deep breathing, go for a walk, or talk to someone you trust."
                    game = "[Play Relaxing Bubbles 🌊](https://neal.fun/ambient-chaos/)"
                    songs_dict = negative_songs_dict
                    book_recommendation = "📖 'The Gifts of Imperfection' by Brené Brown"
                else:
                    overall_sentiment = "NEUTRAL 😐"
                    suggestion = "You're balanced! This is a good time to set new goals or learn something new."
                    game = "[Play Sudoku 🧩](https://sudoku.com/)"
                    songs_dict = neutral_songs_dict
                    book_recommendation = "📖 'Atomic Habits' by James Clear"
                
                col1, col2 = st.columns(2)
                with col1:
                    st.info(f"💡 **Suggestion:** {suggestion}")
                    st.markdown(f"🎮 **Mood Game:** {game}", unsafe_allow_html=True)
                with col2:
                    st.success(f"📚 **Book Recommendation:** {book_recommendation}")
                    
                    # Mood songs
                    st.subheader("🎵 Mood Playlist")
                    for name, track in list(songs_dict.items())[:1]:  # Show only one song to save space
                        st.markdown(f"**{name}**")
                        st.audio(track, format="audio/mp3")

with tab2:
    st.header("📈 Analytics Dashboard")
    
    if st.session_state.history:
        history_df = pd.DataFrame(st.session_state.history)
        
        # Time series analysis
        if 'Timestamp' in history_df.columns:
            history_df['Timestamp'] = pd.to_datetime(history_df['Timestamp'])
            
            # Sentiment over time
            fig_time = px.line(history_df, x='Timestamp', y='Polarity', 
                              title='Sentiment Trend Over Time',
                              markers=True)
            fig_time.add_hline(y=0, line_dash="dash", line_color="gray")
            st.plotly_chart(fig_time, use_container_width=True)
        
        # Distribution charts
        col1, col2 = st.columns(2)
        
        with col1:
            # Sentiment distribution pie chart
            sentiment_counts = history_df['Sentiment'].value_counts()
            fig_pie = px.pie(values=sentiment_counts.values, 
                           names=sentiment_counts.index,
                           title='Sentiment Distribution',
                           color_discrete_map={
                               'POSITIVE 😃': 'green',
                               'NEGATIVE 😢': 'red',
                               'NEUTRAL 😐': 'gray'
                           })
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with col2:
            # Polarity histogram
            fig_hist = px.histogram(history_df, x='Polarity', 
                                   title='Polarity Distribution',
                                   nbins=20,
                                   color_discrete_sequence=['purple'])
            st.plotly_chart(fig_hist, use_container_width=True)
        
        # Subjectivity vs Polarity scatter
        if 'Subjectivity' in history_df.columns:
            fig_scatter = px.scatter(history_df, x='Polarity', y='Subjectivity',
                                    color='Sentiment',
                                    title='Subjectivity vs Polarity Analysis',
                                    hover_data=['Sentence'])
            st.plotly_chart(fig_scatter, use_container_width=True)
        
        # Top words analysis
        st.subheader("📊 Sentence Statistics")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Sentences", len(history_df))
        with col2:
            avg_length = history_df['Sentence'].str.len().mean()
            st.metric("Avg Sentence Length", f"{avg_length:.0f} chars")
        with col3:
            most_common_sentiment = history_df['Sentiment'].mode()[0]
            st.metric("Most Common Sentiment", most_common_sentiment.split()[0])
    else:
        st.info("No data to display yet. Analyze some text first!")

with tab3:
    st.header("☁️ Word Cloud Generator")
    
    if st.session_state.history:
        history_df = pd.DataFrame(st.session_state.history)
        
        # Combine all sentences
        all_text = ' '.join(history_df['Sentence'].tolist())
        
        # Word cloud settings
        col1, col2 = st.columns([2, 1])
        with col2:
            max_words = st.slider("Max Words", 10, 200, 100)
            background_color = st.color_picker("Background Color", "#FFFFFF")
            colormap = st.selectbox("Color Scheme", 
                                   ["viridis", "plasma", "inferno", "magma", "cividis"])
        
        with col1:
            if st.button("Generate Word Cloud"):
                # Generate word cloud
                wordcloud = WordCloud(width=800, height=400, 
                                     max_words=max_words,
                                     background_color=background_color,
                                     colormap=colormap).generate(all_text)
                
                # Display word cloud
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.imshow(wordcloud, interpolation='bilinear')
                ax.axis('off')
                st.pyplot(fig)
                
                # Word frequency table
                st.subheader("📊 Word Frequency")
                from collections import Counter
                words = all_text.lower().split()
                word_freq = Counter(words)
                freq_df = pd.DataFrame(word_freq.most_common(10), 
                                      columns=['Word', 'Frequency'])
                st.dataframe(freq_df)
    else:
        st.info("No data available. Analyze some text first!")

with tab4:
    st.header("📚 Learning Center")
    
    # Educational content
    with st.expander("What is Sentiment Analysis?"):
        st.write("""
        **Sentiment Analysis** is the process of determining the emotional tone behind words. 
        It's used to understand the attitudes, opinions and emotions expressed in text.
        
        **Key Concepts:**
        - **Polarity**: Measures positivity/negativity (-1 to +1)
        - **Subjectivity**: Measures opinion vs fact (0 to 1)
        - **Confidence**: How certain the model is about its prediction
        """)
    
    with st.expander("How to Interpret Results"):
        st.write("""
        **Polarity Scores:**
        - **> 0.1**: Positive sentiment
        - **-0.1 to 0.1**: Neutral sentiment
        - **< -0.1**: Negative sentiment
        
        **Subjectivity Scores:**
        - **0.0**: Very objective (factual)
        - **1.0**: Very subjective (opinionated)
        """)
    
    with st.expander("Tips for Better Mental Health"):
        st.write("""
        1. **Practice Gratitude**: Write 3 things you're grateful for daily
        2. **Mindfulness**: Spend 5 minutes in meditation
        3. **Exercise**: 30 minutes of physical activity
        4. **Connect**: Reach out to friends and family
        5. **Sleep**: Maintain 7-9 hours of quality sleep
        """)
    
    # Interactive Quiz
    st.subheader("🎯 Test Your Knowledge")
    
    quiz_question = st.radio(
        "What does a polarity score of -0.8 indicate?",
        ["Very Positive", "Slightly Positive", "Neutral", "Very Negative"]
    )
    
    if st.button("Check Answer"):
        if quiz_question == "Very Negative":
            st.success("Correct! -0.8 indicates very negative sentiment.")
        else:
            st.error("Try again! Remember: negative values indicate negative sentiment.")

with tab5:
    st.header("🎮 Entertainment Zone")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎮 Mood Games")
        st.markdown("""
        - [Chrome Dino 🦖](https://chromedino.com/)
        - [2048 🎲](https://play2048.co/)
        - [Tetris 🧱](https://tetris.com/play-tetris)
        - [Snake 🐍](https://playsnake.org/)
        - [Pac-Man 👾](https://www.google.com/logos/2010/pacman10-i.html)
        """)
        
        st.subheader("🧘 Relaxation")
        st.markdown("""
        - [Breathing Exercise](https://www.calm.com/)
        - [Nature Sounds](https://asoftmurmur.com/)
        - [Meditation Timer](https://www.insight timer.com/)
        """)
    
    with col2:
        st.subheader("🎵 Music Player")
        
        music_category = st.selectbox("Choose Mood", 
                                     ["Happy", "Calm", "Energetic", "Focus"])
        
        if music_category == "Happy":
            songs = positive_songs_dict
        elif music_category == "Calm":
            songs = neutral_songs_dict
        else:
            songs = negative_songs_dict
        
        for name, track in songs.items():
            with st.container():
                st.markdown(f"**{name}**")
                st.audio(track, format="audio/mp3")
        
        st.subheader("📺 Recommended Videos")
        st.markdown("""
        - [TED Talks on Happiness](https://www.ted.com/topics/happiness)
        - [Motivational Speeches](https://www.youtube.com/results?search_query=motivational+speeches)
        - [Comedy Sketches](https://www.youtube.com/results?search_query=comedy+sketches)
        """)

# Download section at the bottom
if st.session_state.history:
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    
    history_df = pd.DataFrame(st.session_state.history)
    
    with col1:
        # CSV download
        csv = history_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download as CSV",
            data=csv,
            file_name=f"sentiment_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
    
    with col2:
        # JSON download
        json_data = history_df.to_json(orient='records')
        st.download_button(
            label="📥 Download as JSON",
            data=json_data,
            file_name=f"sentiment_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json"
        )
    
    with col3:
        # Excel download (requires openpyxl)
        try:
            import io
            buffer = io.BytesIO()
            with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                history_df.to_excel(writer, sheet_name='Sentiment Analysis', index=False)
            excel_data = buffer.getvalue()
            
            st.download_button(
                label="📥 Download as Excel",
                data=excel_data,
                file_name=f"sentiment_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                mime="application/vnd.ms-excel"
            )
        except ImportError:
            st.info("Install openpyxl for Excel export: pip install openpyxl")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>Made with ❤️ using Streamlit | © 2024 Sentiment Analyzer Pro</p>
</div>
""", unsafe_allow_html=True)