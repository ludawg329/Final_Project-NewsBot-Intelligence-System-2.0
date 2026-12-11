# Deployment Instructions (short version)

1. **Colab:** open `notebooks/07_System_Integration.ipynb` with `githubtocolab.com` in place of `github.com`, then **Runtime → Run all**. Everything installs and loads automatically.
2. **Local:**
   ```bash
   git clone https://github.com/ludawg329/Final_Project-NewsBot-Intelligence-System-2.0.git
   cd Final_Project-NewsBot-Intelligence-System-2.0/ITAI2373-NewsBot-Final
   pip install -r requirements.txt && python -m spacy download en_core_web_sm
   python -m pytest -q tests
   ```
3. **Use:** `from src.newsbot_system import NewsBot2IntegratedSystem; bot = NewsBot2IntegratedSystem().build()`.
4. **Web app:** live at <https://newsbot-waynelu-v2.streamlit.app/>. Run it locally with `pip install -r app/requirements.txt && streamlit run app/streamlit_app.py`, or deploy your own copy on Streamlit Community Cloud with main file `ITAI2373-NewsBot-Final/app/streamlit_app.py`.
5. **News job:** `.github/workflows/collect-news.yml` collects and labels news twice an hour into the `news-data` branch (free on public repositories). Optional: add a `FINNHUB_API_KEY` secret and a `WATCHLIST` variable (up to 25 tickers) for ticker news. In the Streamlit app's secrets, `FINNHUB_API_KEY` turns on ticker news and company lookups in the chat, and an optional `MARKETAUX_API_KEY` adds a fallback.

Full details, configuration and offline fallbacks: [deployment_guide.md](deployment_guide.md).
