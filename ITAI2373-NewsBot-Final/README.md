# Final_Project: NewsBot Intelligence System 2.0

**Author:** Wayne Lu  
**Course:** ITAI 2373, Natural Language Processing, Houston Community College  
**Instructor:** Professor Sridhar Ganti  
**Due:** Friday, December 11, 2026, 11:59 PM CT (24-hour grace period; presentations are scheduled during the final week)

NewsBot 2.0 builds on my midterm, the Market NewsBot Intelligence System
([ITAI2373-NewsBot-Midterm](https://github.com/ludawg329/ITAI2373-NewsBot-Midterm)). The midterm sorts market news into topics, scores tone, pulls out names and numbers, and checks a watchlist. The final grows that into a full news intelligence system with topic discovery, summaries, multiple languages, and a question-and-answer interface.

**Main notebook (working first version, runs end to end):** [`notebooks/NewsBot_2.0_Final_Project.ipynb`](notebooks/NewsBot_2.0_Final_Project.ipynb) · Plan: [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) (course instructions are on Canvas).

## Required Modules (Advanced Analysis, 75 pts)

### Module A: Advanced Content Analysis Engine (Topic Modeling, 20 pts)
- [ ] Enhanced multi-level classification with confidence scoring
- [ ] Topic discovery with LDA and NMF, plus topic evolution over time
- [ ] Interactive topic visualization and content clustering
- [ ] Sentiment evolution (tone tracked over time)
- [ ] Entity relationship mapping (people, organizations, events)

### Module B: Language Understanding & Generation (20 pts)
- [ ] Article summarization (extractive and/or abstractive)
- [ ] Content enhancement and automatic insight generation
- [ ] Semantic search with embeddings
- [ ] Query understanding and query expansion

### Module C: Multilingual Intelligence (20 pts)
- [ ] Language detection with confidence
- [ ] Translation integration
- [ ] Cross-language coverage comparison
- [ ] Cultural and regional context

### Module D: Conversational Interface (15 pts)
- [ ] Intent classification for user queries
- [ ] Natural language queries, including multi-part questions ("Show me positive tech news from this week")
- [ ] Conversation context and follow-up questions
- [ ] Helpful responses, personalized insights, and on-demand export of reports and charts

### System Integration
- [ ] All modules connected in one system (`notebooks/07_System_Integration.ipynb`)
- [ ] Error handling and logging, unit tests for key functions
- [ ] All notebooks run end to end in Google Colab

## Deliverables

GitHub repository (50 pts): public, folder `ITAI2373-NewsBot-Final/`, structure below, `requirements.txt`, docstrings, tests, meaningful commits.

| Deliverable | File name | Notes |
|---|---|---|
| Technical Documentation | `FP_TechnicalDoc_WayneLu_[GroupName]_ITAI2373.pdf` | Architecture, API reference, installation, configuration |
| Executive Summary | `FP_ExecutiveSummary_WayneLu_[GroupName]_ITAI2373.pdf` | Overview, value proposition, ROI, use cases, competitive analysis |
| Reflective Journal | `FP_ReflectiveJournal_[GroupName]_ITAI2373.pdf` | 3 pages: contributions, challenges, lessons, future improvements |
| Presentation (choose one) | `FP_Presentation_WayneLu_[GroupName]_ITAI2373.pptx` or `FP_VideoPresentation_WayneLu_[GroupName]_ITAI2373.mp4` | 15–20 slides with speaker notes, or a 10–15 min video |
| Web app (bonus, 30 pts) | live URL | Deployed app, code in repo, deployment and user guide |

`[GroupName]` is still to be decided (see open questions in the plan).

- [ ] Technical Documentation PDF
- [ ] Executive Summary PDF
- [ ] Presentation (.pptx with speaker notes, or video)
- [ ] Reflective Journal PDF
- [ ] User guide, FAQ, tutorial notebooks, demo video
- [ ] 15-minute presentation with a live demo
- [ ] Bonus: web app (30 pts) · research extension (20 pts)

## Grading (200 points + up to 50 bonus)

Core requirements: Repository 50 · Advanced analysis 75 · Documentation 40 (technical 15, user 15, business 10) · Presentation 35.  
Assessment view: Technical excellence 100 (code quality 25, features 50, integration 15, innovation 10) · Documentation 50 · Presentation 50.

## Repository Layout

```
ITAI2373-NewsBot-Final/
├── README.md
├── requirements.txt
├── config/          settings.py, api_keys_template.txt (no real keys)
├── src/
│   ├── data_processing/   text_preprocessor, feature_extractor, data_validator
│   ├── analysis/          classifier, sentiment_analyzer, ner_extractor, topic_modeler
│   ├── language_models/   summarizer, generator, embeddings
│   ├── multilingual/      translator, language_detector, cross_lingual_analyzer
│   ├── conversation/      query_processor, intent_classifier, response_generator
│   └── utils/             visualization, evaluation, export
├── notebooks/       NewsBot_2.0_Final_Project.ipynb (main), 01–07 section notebooks
├── tests/           test_preprocessing, test_classification, test_topic_modeling, test_integration
├── data/            raw/, processed/, models/, results/
├── docs/            technical_documentation, user_guide, api_reference, deployment_guide,
│                    deployment_instructions, contributions, PROJECT_PLAN
└── reports/         executive_summary.pdf, technical_report.pdf, presentation_slides.pdf
```

*Informational only, not investment, tax, or legal advice.*
