# NewsBot 2.0: Future Enhancements Roadmap

Planned enhancements after the ITAI 2373 final submission (December 2026). Each one addresses a limit described in the technical documentation, and each is tracked as a GitHub issue labeled enhancement.

*Informational only, not investment, tax, or legal advice.*

## Completed- **Web front end (December 2026):** live Streamlit app at [newsbot-waynelu-v2.streamlit.app](https://newsbot-waynelu-v2.streamlit.app/) (`app/streamlit_app.py`): article and batch analysis, ticker news, live feeds, news history and the chat. Next step: a FastAPI service so other tools can call NewsBot.- **24/7 news collection (December 2026):** a GitHub Actions job (`.github/workflows/collect-news.yml`) labels headlines from ten free feeds twice an hour and saves them to the `news-data` branch, which builds the dated history that the modern-training-data item needs.## Planned enhancements

| Priority | Enhancement | Why it matters | Approach | Done when |
|---|---|---|---|---|
| Next | Modern training data | The topic model learned from 1987 newswire, so modern topics (AI chips, crypto, data centers) get low confidence or wrong labels | Fine-tune FinBERT or RoBERTa on recent labeled financial headlines; keep the confidence score and review flag | Held-out accuracy of at least 0.90 on 2024-2026 headlines, with under 10% sent to review |
| Next | Real multilingual feeds | Multilingual tests use a small set of sentences I wrote | Collect Spanish, French and German business RSS feeds; build a translation test set; switch search to a multilingual embedding model (paraphrase-multilingual-mpnet-base-v2) | The same event compared across languages on real feeds, and search across languages without translating first |
| ✅ Done | Web front end | Notebooks are hard for non-technical users | Streamlit app on top of src/: article analysis, chat, daily digest and watchlist alerts; deploy on Streamlit Community Cloud | A public URL that uses the same src/ package and passes the same tests |
| Next | Market context and alerts | Traders want to know which news touches their tickers and whether the market reacted | Add modern English news feeds; tag tickers (cashtags plus a company-name to ticker map); join each headline to the same-day price move from a free market-data source; send watchlist alerts for high-confidence bullish or bearish news | Each digest item shows its tickers and same-day % move, and alerts fire for watchlist tickers |
| Next | Easy install and demo | Most traders will not run a notebook | Package as pip install newsbot (pyproject.toml), add a Docker image and a hosted demo, and put a short demo GIF or video in the README | A new user can try NewsBot with one command or one click |
| Later | Commercial-friendly tone model | Financial PhraseBank is CC BY-NC-SA (non-commercial), which blocks paid products | Retrain the tone model on permissively licensed or self-labeled financial headlines and compare with the current 0.783 accuracy | A tone model that allows commercial use at similar accuracy |
| Later | Launch and community | Users and contributors gather in a few places | Share on r/algotrading, r/investing, Hacker News (Show HN) and LinkedIn; add CONTRIBUTING.md and issue templates | First outside users and contributors, with their feedback logged as issues |
| Later | Relation extraction | Typed entity links come from verb rules | Train a relation classifier on deal news (acquirer, target, amount) | Precision of at least 0.80 on 100 hand-labeled deal articles |
| Later | User testing | The ROI estimate assumes about 40 minutes saved per day | Pilot with 3-5 users; log their questions; measure news-triage time before and after; retrain the intent model on real questions | Measured time saved compared with the base case in the executive summary |

## Smaller follow-ups

| Item | Notes |
|---|---|
| Abstractive summary comparison | distilBART vs. extractive summaries, scored with ROUGE and grounding |
| Fresh intent test set | The current held-out intent questions were used during development |
| Pinned dependency versions | A lock file so Colab runs are reproducible |
| Daily feed collector | A scheduled job that saves dated feed items for real topic and tone trends |

## How to contribute

Pick an issue labeled enhancement, open a branch, add or update tests in tests/, and run python -m pytest -q tests before opening a pull request.
