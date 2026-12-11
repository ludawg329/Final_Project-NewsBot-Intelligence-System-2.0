# NewsBot 2.0 Roadmap

Planned enhancements after the ITAI 2373 final submission (December 2026). Each one addresses a limit described in the technical documentation, and each is tracked as a GitHub issue labeled enhancement.

*Informational only, not investment, tax, or legal advice.*

## Planned enhancements

| Priority | Enhancement | Why it matters | Approach | Done when |
|---|---|---|---|---|
| Next | Modern training data | The topic model learned from 1987 newswire, so modern topics (AI chips, crypto, data centers) get low confidence or wrong labels | Fine-tune FinBERT or RoBERTa on recent labeled financial headlines; keep the confidence score and review flag | Held-out accuracy of at least 0.90 on 2024-2026 headlines, with under 10% sent to review |
| Next | Real multilingual feeds | Multilingual tests use a small set of sentences I wrote | Collect Spanish, French and German business RSS feeds; build a translation test set; switch search to a multilingual embedding model (paraphrase-multilingual-mpnet-base-v2) | The same event compared across languages on real feeds, and search across languages without translating first |
| Next | Web front end | Notebooks are hard for non-technical users | Streamlit app on top of src/: article analysis, chat, daily digest and watchlist alerts; deploy on Streamlit Community Cloud | A public URL that uses the same src/ package and passes the same tests |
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
