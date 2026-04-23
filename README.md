# Sentiment Analysis Tool

An NLP tool that automatically classifies customer reviews as Positive, Negative or Neutral using VADER and TextBlob sentiment analysis.

## Overview

Businesses receive thousands of customer reviews every day. Reading each one manually is impossible. This tool automatically detects the emotional tone of any text — instantly and at scale — using two different NLP approaches and comparing their results.

## Results

| Metric | Value |
|--------|-------|
| Reviews analysed | 15 |
| Positive | 8 (53%) |
| Negative | 4 (27%) |
| Neutral | 3 (20%) |
| Most positive score | 0.905 |
| Most negative score | -0.852 |
| Average score | 0.230 |

## Charts

### Sentiment Distribution
![Sentiment Distribution](sentiment_distribution.png)

### Sentiment Scores per Review
![Sentiment Scores](sentiment_scores.png)

### VADER vs TextBlob Comparison
![VADER vs TextBlob](vader_vs_textblob.png)

## How to Run

```bash
git clone https://github.com/Paddu2006/sentiment-analysis-tool.git
cd sentiment-analysis-tool
pip install pandas matplotlib vaderSentiment textblob
python sentiment.py
```

## Tech Stack
Python, Pandas, VADER, TextBlob, Matplotlib

## What I Learned
- How VADER sentiment analysis works on real text
- How TextBlob computes polarity scores
- How two NLP tools compare on the same data
- How sentiment analysis powers business intelligence

## License
MIT License