# Sentiment Analysis Tool
# By Padma Shree
# Project 18 of 25

import pandas as pd
import matplotlib.pyplot as plt
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob

# Step 1 - Setup
print("=== SENTIMENT ANALYSIS TOOL ===")
analyser = SentimentIntensityAnalyzer()

# Step 2 - Sample reviews
reviews = [
    "This product is absolutely amazing! Best purchase I ever made.",
    "Terrible quality. Complete waste of money. Very disappointed.",
    "It's okay. Nothing special but does the job.",
    "Exceeded all my expectations! Highly recommend to everyone.",
    "Worst experience ever. Customer service was horrible.",
    "Pretty good product. Would buy again.",
    "Not worth the price. Quality is below average.",
    "Outstanding! Five stars without any hesitation.",
    "Decent product. Average quality for the price.",
    "Broke after two days. Absolute garbage. Avoid!",
    "Loving it so far! Great value for money.",
    "Mediocre at best. Expected much better.",
    "Fantastic! Exceeded my expectations completely.",
    "Poor packaging but product itself is fine.",
    "Best thing I bought this year. Simply outstanding!"
]

# Step 3 - Analyse sentiments
print("\nAnalysing reviews...")
results = []
for review in reviews:
    # VADER analysis
    vader_scores = analyser.polarity_scores(review)
    vader_sentiment = "Positive" if vader_scores["compound"] >= 0.05 else \
                      "Negative" if vader_scores["compound"] <= -0.05 else "Neutral"

    # TextBlob analysis
    blob = TextBlob(review)
    textblob_score = blob.sentiment.polarity

    results.append({
        "review": review[:50] + "...",
        "vader_score": round(vader_scores["compound"], 3),
        "vader_sentiment": vader_sentiment,
        "textblob_score": round(textblob_score, 3)
    })

df = pd.DataFrame(results)
print(df[["review", "vader_sentiment", "vader_score"]].to_string())

# Step 4 - Summary
print("\n=== SENTIMENT SUMMARY ===")
print(df["vader_sentiment"].value_counts())
print(f"\nAverage sentiment score: {df['vader_score'].mean():.3f}")
print(f"Most positive review score: {df['vader_score'].max():.3f}")
print(f"Most negative review score: {df['vader_score'].min():.3f}")

# Step 5 - Charts
# Chart 1 - Sentiment distribution
df["vader_sentiment"].value_counts().plot(
    kind="pie", autopct="%1.1f%%",
    colors=["green", "red", "gray"],
    figsize=(8,8)
)
plt.title("Sentiment Distribution of Customer Reviews")
plt.savefig(r"C:\Users\Padma shree jena\Desktop\PadduDS_Journey\04_capstone\sentiment_analysis\sentiment_distribution.png")
plt.show()
print("Chart 1 saved!!")

# Chart 2 - Sentiment scores
plt.figure(figsize=(12,6))
colors = ["green" if s >= 0.05 else "red" if s <= -0.05 else "gray"
          for s in df["vader_score"]]
plt.bar(range(len(df)), df["vader_score"], color=colors)
plt.axhline(y=0, color="black", linestyle="--")
plt.axhline(y=0.05, color="green", linestyle="--", alpha=0.5)
plt.axhline(y=-0.05, color="red", linestyle="--", alpha=0.5)
plt.title("Sentiment Scores for Each Review")
plt.xlabel("Review Number")
plt.ylabel("Sentiment Score")
plt.tight_layout()
plt.savefig(r"C:\Users\Padma shree jena\Desktop\PadduDS_Journey\04_capstone\sentiment_analysis\sentiment_scores.png")
plt.show()
print("Chart 2 saved!!")

# Chart 3 - VADER vs TextBlob comparison
plt.figure(figsize=(12,6))
plt.scatter(df["vader_score"], df["textblob_score"], color="purple", alpha=0.7, s=100)
plt.axhline(y=0, color="gray", linestyle="--")
plt.axvline(x=0, color="gray", linestyle="--")
plt.title("VADER vs TextBlob Sentiment Scores")
plt.xlabel("VADER Score")
plt.ylabel("TextBlob Score")
plt.tight_layout()
plt.savefig(r"C:\Users\Padma shree jena\Desktop\PadduDS_Journey\04_capstone\sentiment_analysis\vader_vs_textblob.png")
plt.show()
print("Chart 3 saved!!")

print("\nSentiment analysis complete!!")