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

Full details, configuration and offline fallbacks: [deployment_guide.md](deployment_guide.md).
