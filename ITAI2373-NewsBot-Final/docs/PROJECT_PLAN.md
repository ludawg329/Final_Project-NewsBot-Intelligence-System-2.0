# NewsBot Intelligence System 2.0: Project Plan

**Author:** Wayne Lu · **Course:** ITAI 2373 · **Due:** Friday, Dec 11, 2026, 11:59 PM CT (24-hour grace period, then 5% per day, 2-day maximum)  
**Time budget:** about 5–7 hours a week (full-time job, full-time student, family of 5), so 40–55 hours total over 8 weeks. The plan keeps a buffer. If a week slips, cut from the "stretch" items first, never from the required deliverables.

## Guiding rules
- **Reuse the midterm.** It already has the mpnet + LogReg topic model (95% test), the PhraseBank tone model (78%), spaCy entities, the watchlist and ethics rules, the Reuters data (1,703 articles), cached embeddings, and the live Fed/SEC feed reader. Move that code into `src/` modules instead of rewriting it.
- **Small and working beats big and broken.** Grading favors complete, working features (50 pts) and integration (15 pts).
- **Write as you go.** Each week ends with 2–3 paragraphs in `docs/technical_documentation.md` and a commit. The final-week PDFs are then mostly assembly.
- **Free tools that run in Colab:** scikit-learn LDA/NMF, sentence-transformers, `langdetect`, Helsinki-NLP MarianMT translation models, networkx, pyLDAvis or plotly.
- **Dated, multilingual data.** The Reuters set has no dates and is English only. In Week 1, start a small daily collector of public RSS feeds (Fed, SEC, ECB press releases in several languages, plus a few Spanish, French, and German business feeds). Six weeks of dated items gives real material for topic evolution, sentiment over time, and cross-language comparison.

## Week by week

| Week | Dates | Focus | Output (commit at end of week) | Hours |
|---|---|---|---|---|
| 1 | Oct 19–25 | **Setup and port the midterm** | Move preprocessing, classifier, tone, and NER code into `src/data_processing` and `src/analysis`; `requirements.txt` with versions; copy Reuters data into `data/raw`; start the RSS collector (dated items saved to `data/raw/feeds/`); `01_Data_Exploration.ipynb`. **Email Professor Ganti the open questions below.** | 5–6 |
| 2 | Oct 26–Nov 1 | **Module A, part 1: topics** | `topic_modeler.py` with LDA and NMF (scikit-learn), top words, interactive chart (pyLDAvis or plotly), article clustering by topic mix; `03_Topic_Modeling.ipynb`; `test_topic_modeling.py` | 6 |
| 3 | Nov 2–8 | **Module A, part 2: classification, tone over time, entities** | Two-level labels (topic, then watchlist or sub-theme) with confidence scores; tone over time on the collected feed items; entity co-occurrence graph (networkx); `02_Advanced_Classification.ipynb`; `test_classification.py` | 6–7 |
| 4 | Nov 9–15 | **Module B: summaries and search** | Extractive summaries (sentence ranking with mpnet embeddings), with a small abstractive model (distilbart) as a stretch goal; semantic search over the cached embeddings; query expansion (WordNet plus nearest-neighbor terms); auto "key findings"; `04_Language_Models.ipynb` | 6–7 |
| 5 | Nov 16–22 | **Module C: multiple languages** | Language detection with confidence (`langdetect`); MarianMT translation to English, then run the existing topic and tone models; compare coverage of the same events across languages (topic and tone by language); short notes on regional perspective; `05_Multilingual_Analysis.ipynb` | 6–7 |
| 6 | Nov 23–29 | **Module D: conversational interface** (Thanksgiving Nov 26, light week) | Intent classifier (rules plus a small LogReg on example queries: search, summarize, sentiment, trend, entity, export); parser for time, tone, and topic filters ("positive tech news this week"); conversation memory for follow-ups; CSV and chart export; `06_Conversational_Interface.ipynb` | 4–5 |
| 7 | Nov 30–Dec 6 | **Integration, tests, bonus decision** | `07_System_Integration.ipynb` runs end to end in Colab; `test_integration.py`; error handling and logging. **Web app bonus only if Weeks 1–6 are done:** a Streamlit app on top of the same `src/` code (Streamlit Community Cloud or Hugging Face Spaces, which needs Wayne's own account). Draft the user guide, FAQ, API reference, and deployment guide. | 6–7 |
| 8 | Dec 7–11 | **Docs and presentation** | Technical Documentation PDF; Executive Summary PDF (ROI, use cases, competitive analysis versus Bloomberg, Refinitiv, and free news apps); Reflective Journal (3 pages); presentation (15–20 slides with speaker notes, or a 10–15 min video); demo video; final Colab run; submit on Canvas by **Fri Dec 11, 11:59 PM CT**. The live 15-minute presentation date is TBD (final week). | 7+ |

**Cheap research-bonus angles (20 pts), only if time allows:** real-time processing (the live feed reader already exists), personalization (the watchlist already exists), and few-shot labeling of a new category (data centers) with the embeddings. Each is a small add-on, not a new system.

**Stretch items, cut first if behind:** abstractive summaries, interactive topic visuals beyond one chart, cultural-context analysis beyond a short write-up, the web app, and the research bonus.

## File names (submitter name: WayneLu)
- `FP_TechnicalDoc_WayneLu_[GroupName]_ITAI2373.pdf`
- `FP_ExecutiveSummary_WayneLu_[GroupName]_ITAI2373.pdf`
- `FP_ReflectiveJournal_[GroupName]_ITAI2373.pdf`
- `FP_Presentation_WayneLu_[GroupName]_ITAI2373.pptx` **or** `FP_VideoPresentation_WayneLu_[GroupName]_ITAI2373.mp4`
- In the repo: `reports/executive_summary.pdf`, `reports/technical_report.pdf`, `reports/presentation_slides.pdf`

**[GroupName] needs a decision.** Do not fill it with a generic one-person label. Ask Professor Ganti what to put there for a one-person submission, or pick a short team-style name (for example "MarketNewsBot") once he confirms.

## Open questions for Professor Ganti
1. **Team or solo:** the instructions assume teams (15-minute team presentation, "Team Coordination" worth 10 pts, a group reflective journal). Is a one-person project allowed, and how are the team-coordination points graded for it?
2. **[GroupName] slot** in the file names for a one-person submission.
3. **Due date:** the PDF says "August 7, 2024", an old date. Confirm Dec 11, 2026, 11:59 PM CT, and the date and time of the live presentation.
4. **Presentation format:** is the 15-minute presentation live (in class or Zoom), with the .pptx or video as the file deliverable, or does the recorded video replace the live session?
5. **Repo location:** a standalone repo with an `ITAI2373-NewsBot-Final/` folder, or that folder inside one portfolio repo with the midterm?
6. **Reflective journal:** 3 pages "group reflection". Is the same length expected from one person?
7. **Data:** OK to keep Reuters-21578 plus self-collected public RSS feeds (including non-English feeds) as the data sources?
8. **Tools:** are free hosted models (Hugging Face) fine? Is a paid LLM API allowed or expected? (The plan assumes free models only.)
9. **Contribution file:** the instructions name a contributions file in `docs/`. Is `docs/contributions.md` acceptable?
10. **Course materials:** the instruction PDFs and starter notebook are kept out of this public repo. Is it OK to reference them by name?
