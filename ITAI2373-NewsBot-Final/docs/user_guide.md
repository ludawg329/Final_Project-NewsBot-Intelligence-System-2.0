# NewsBot 2.0: User Guide

*For readers who want answers from the news, not code. Informational only, not investment, tax, or legal advice.*

## What NewsBot does

Give NewsBot a news article, or ask it a question in plain English. It tells you:

- **What the story is about** (for example *Interest Rates* or *Crude Oil*) and **how sure it is**. Low-confidence labels are marked for a person to check.
- **The market tone:** Bullish, Bearish or Neutral, and which sentences drive it.
- **Who is involved:** companies, people and places, and how they are connected.
- **A short summary**, with notes explaining market terms (for example what a *discount rate* is).
- **Related stories** that match by meaning, not just by the same words.
- It also reads **Spanish, French and German** news by translating it first.

## Getting started (no installation)

1. Open the project page: <https://github.com/ludawg329/Final_Project-NewsBot-Intelligence-System-2.0>.
2. Go to `ITAI2373-NewsBot-Final/notebooks/` and open **`06_Conversational_Interface.ipynb`** (chat) or **`07_System_Integration.ipynb`** (article analysis).
3. Open it in Google Colab: in the address bar, change `github.com` to `githubtocolab.com` and press Enter.
4. Click **Runtime → Run all**. The first run takes a few minutes while it installs tools and loads the models.

## Asking questions

Type a question in a cell like this:

```python
bot.query_interface("show me bearish oil news")
```

| You want to... | Try asking |
|---|---|
| Find stories | "show me bearish oil news", "news about Japan and trade", "find yen news" |
| Narrow the last results | "only the bullish ones", "only from last month" |
| Read less | "summarize the first one", "summarize them" |
| See who is involved | "who is in these?" |
| Count things | "how many interest rate articles are bearish?" |
| See change over time | "how did oil tone change over time?" |
| Compare | "compare oil and trade tone" |
| See connections | "how is Japan connected to OPEC?" |
| Save results | "export them", "export them as a chart" |
| Do two things at once | "find yen news; then summarize them" |
| Get help | "help" |

NewsBot remembers your last search, so follow-ups like "only the bullish ones" keep the earlier topic.

## Analyzing your own article

```python
result = bot.comprehensive_analysis("Paste the article text here ...")
result["classification"]   # topic, confidence, review flag, themes
result["sentiment"]        # tone, confidence, emotions, key sentences
result["summary"]          # one-sentence summary
result["enhancements"]     # term explanations, key numbers, related articles
```

For many articles at once: `bot.batch_analysis([text1, text2, ...])` returns a table.

## Reading the results

- **Confidence** is between 0 and 1. Above 0.9 the topic is almost always right; under 0.6 the article is flagged `review: True`, so a person should check it.
- **Tone** is right about four times out of five. Treat it as a signal, not a verdict.
- **Net tone** (in trends) runs from −1 (all bearish) to +1 (all bullish).
- **Summaries** are made of the article's own sentences, so they never add facts that aren't there.

## FAQ

**Why are the example stories from 1987?** The training data is the Reuters-21578 collection, a standard public research set. Live Federal Reserve and SEC headlines are added in notebook 07. Time phrases like "this week" mean the last week of the collection.

**It labeled a modern headline with the wrong topic.** The model learned from 1987 market news, so new subjects (crypto, AI chips) can be misread. Check the confidence and the `review` flag.

**Translation didn't work.** The translation models download on first use (about 300 MB each). On a slow or blocked connection NewsBot keeps the original text and still analyzes it, less accurately.

**Is this investment advice?** No. NewsBot organizes and summarizes public news. Decisions are yours.

**Does it store my data?** No personal data is collected. Exports go only to the `data/results/` folder of your own session.

## Troubleshooting

| Problem | Fix |
|---|---|
| `HTTP Error 404` when loading data in Colab | The repository must be public (it is). Rerun the setup cell. |
| `Feed unavailable (Federal Reserve)` | The feed server refused or timed out. Rerun later; set `NEWSBOT_USER_AGENT` to include a contact email (the SEC asks for one). Everything else keeps working. |
| `spaCy model en_core_web_sm not installed` | Run `!python -m spacy download en_core_web_sm`, then **Runtime → Restart session** and run all again. |
| Warnings like "using the LSA fallback" | A model could not load, so a simpler built-in method is being used. Results are a little less accurate; rerun the setup cell. |
| Colab says it can't open a pop-up | Allow pop-ups for colab.research.google.com (address-bar icon) and retry. |
| Running out of memory | **Runtime → Restart session**, then run only the notebook you need. |

## Web app (no setup needed)

**Live app:** [https://newsbot-waynelu-v2.streamlit.app/](https://newsbot-waynelu-v2.streamlit.app/). It opens in any browser, on a computer or a phone, with no sign-in. If nobody has used it for a while it is asleep: click the wake-up button and wait about a minute while it starts and trains.

The web app runs in *lite* mode to fit free hosting (lighter text embeddings, no translation models, a simpler entity finder). Topic accuracy on held-out articles is about 95.6%, and tone uses the same Financial PhraseBank model as the notebooks. For the full models, use the notebooks.

| Tab | What to do | What you get |
|---|---|---|
| **Analyze an article** | Paste an article or headline (title optional), click **Analyze** | Topic with confidence and a review flag, tone with the sentences behind it, language, entities and relationships, a summary, hidden topics, terms explained, key numbers and related 1987 articles |
| **Batch headlines** | Paste one headline per line, or upload a CSV with a `title` column (up to 500 rows), click **Analyze batch** | A table with topic, confidence, review flag, tone and summary for each line, a tone chart and a **Download results (CSV)** button |
| **Ticker news** | Type a stock ticker (for example TSLA) and choose how many days back | Recent company news from Finnhub (or Marketaux when Finnhub has none) with topic and tone, a tone chart, net tone by day, links to each article, a CSV download, and an in-depth analysis of any article you pick. Needs the app owner's free Finnhub key; the Marketaux key is optional (see the deployment guide) |
| **Live feeds** | Pick feeds by group (central banks and regulators, economic data, market news), or add any RSS feed | The latest items from each feed with topic and tone, a tone filter, a headline search and a tone-by-source chart. Refreshed at most every 10 minutes |
| **News history** | Filter by source or topic, or search (for example "rates" or "TSLA") | Everything the GitHub news job has collected (every 30 minutes), with net tone by day, the topic mix and a CSV download |
| **Ask NewsBot** | Choose **Current news** or **1987 Reuters archive**, then type a question | Current news searches every headline the news job has collected plus the latest items from all feeds (titles and short descriptions, not full articles). The archive searches the 1,703 Reuters articles from 1987. Both use the same filters and follow-ups as notebook 06 (topic, tone, time, names, summaries, comparisons). Each visitor has their own conversation. In Current news, naming a company or ticker ("latest Tesla news", "any news on $CRWV") first fetches its last 7 days of news from Finnhub (or Marketaux when Finnhub has none), so you can ask about any listed company, not only the watchlist |
| **About** | | What the system does, the data and the licenses |

**Feeds included:** Federal Reserve press releases and speeches, SEC, CFTC, European Central Bank, Bank of England, BLS economic indicators, MarketWatch, Seeking Alpha and Investing.com. Official feeds are public; market-news feeds are for personal use, and every headline links back to the publisher.

**Limits to keep in mind:** the classifier was trained on 1987 Reuters news, so modern subjects (crypto, AI chips, EVs) can get the wrong topic, so check the confidence and review flag. Tone is right about four times in five: treat it as a signal, never as a trading trigger. *Informational only, not investment, tax, or legal advice.*
