import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
from sentiment import train_model, predict_sentiment, clean_text
import os

st.set_page_config(page_title="Sentiment Analysis", layout="wide")
st.title("Customer Review Sentiment Analysis")

@st.cache_resource
def load_model():
    if not os.path.exists("sentiment_model.pkl"):
        train_model("reviews.csv")
    model = joblib.load("sentiment_model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    return model, vectorizer

@st.cache_data
def load_data():
    return pd.read_csv("reviews.csv")

model, vectorizer = load_model()
df = load_data()

# --- Live Prediction ---
st.header("Analyze a Review")
user_input = st.text_area("Enter a customer review:", height=100)
if st.button("Analyze Sentiment"):
    if user_input.strip():
        prediction, probs = predict_sentiment(user_input, model, vectorizer)
        col1, col2, col3 = st.columns(3)
        color = {"positive": "green", "negative": "red", "neutral": "orange"}
        st.markdown(f"### Sentiment: :{color[prediction]}[{prediction.upper()}]")
        col1.metric("Positive", f"{probs['positive']*100:.1f}%")
        col2.metric("Negative", f"{probs['negative']*100:.1f}%")
        col3.metric("Neutral", f"{probs['neutral']*100:.1f}%")
    else:
        st.warning("Please enter a review.")

# --- Dataset Overview ---
st.header("Dataset Analysis")

col1, col2, col3 = st.columns(3)
col1.metric("Total Reviews", len(df))
col2.metric("Positive", len(df[df["sentiment"] == "positive"]))
col3.metric("Negative", len(df[df["sentiment"] == "negative"]))

# --- Sentiment Distribution ---
st.subheader("Sentiment Distribution")
sent_counts = df["sentiment"].value_counts().reset_index()
sent_counts.columns = ["sentiment", "count"]
fig1 = px.pie(sent_counts, names="sentiment", values="count",
              color="sentiment",
              color_discrete_map={"positive": "green", "negative": "red", "neutral": "orange"},
              title="Overall Sentiment Distribution")
st.plotly_chart(fig1, use_container_width=True)

# --- Sentiment by Product ---
st.subheader("Sentiment by Product")
product_sentiment = df.groupby(["product", "sentiment"]).size().reset_index(name="count")
fig2 = px.bar(product_sentiment, x="product", y="count", color="sentiment",
              color_discrete_map={"positive": "green", "negative": "red", "neutral": "orange"},
              title="Sentiment Breakdown by Product",
              barmode="group")
st.plotly_chart(fig2, use_container_width=True)

# --- Sentiment Over Time ---
st.subheader("Sentiment Over Time")
df["date"] = pd.to_datetime(df["date"])
df["month"] = df["date"].dt.to_period("M").astype(str)
time_sentiment = df.groupby(["month", "sentiment"]).size().reset_index(name="count")
fig3 = px.line(time_sentiment, x="month", y="count", color="sentiment",
               color_discrete_map={"positive": "green", "negative": "red", "neutral": "orange"},
               title="Sentiment Trend Over Time")
st.plotly_chart(fig3, use_container_width=True)

# --- Raw Data ---
st.subheader("Review Data")
sentiment_filter = st.selectbox("Filter by sentiment", ["All", "positive", "negative", "neutral"])
if sentiment_filter != "All":
    filtered = df[df["sentiment"] == sentiment_filter]
else:
    filtered = df
st.dataframe(filtered[["product", "review", "sentiment", "date"]], use_container_width=True)