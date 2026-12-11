# Individual Contributions

**Team:** Wayne Lu (individual project; I filled every role).

| Area | My work |
|---|---|
| Problem and business case | Chose market news for individual investors and small-business owners; defined the use cases (topic routing, tone, entities, watchlist, digest) in the midterm and extended them for 2.0 |
| Data | Selected Reuters-21578 and Financial PhraseBank, cleaned and de-duplicated the data, cached the embeddings, joined the original 1987 dates back on, set up the Fed/SEC feed reader |
| Module A | Two-level classifier with confidence and review flag; LDA/NMF topic discovery with quality metrics and trends; tone model with emotions, trends and anomaly detection; entity graph with typed links |
| Module B | Extractive summaries with quality checks, semantic search with query expansion, content enhancement and automatic insights |
| Module C | Language detection, MarianMT translation with a quality check, cross-language comparison, regional context |
| Module D | Hybrid intent classifier, filters (topic, tone, time, entity), multi-part questions, conversation memory, export |
| Engineering | `src/` package structure, configuration, error handling and fallbacks, 58 unit tests, seven section notebooks, the Streamlit web app and the GitHub news job |
| Documentation and presentation | README, technical documentation, user guide, API reference, deployment guide, executive summary, reflective journal, slides |

## Use of AI assistance

As the course allows, I used AI assistants while building this project: to help write and debug code, to move the notebook code into the `src/` modules, to draft unit tests, and to draft documentation. I made the design decisions, chose the data and methods, reviewed and ran all code, and checked every result reported in this repository. All external data, models and libraries are credited in the README.
