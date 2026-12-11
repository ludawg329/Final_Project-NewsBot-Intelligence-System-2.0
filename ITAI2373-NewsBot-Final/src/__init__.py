"""NewsBot Intelligence System 2.0 (ITAI 2373 final project, Wayne Lu).

Packages: data_processing, analysis, language_models, multilingual, conversation, utils.
The integrated system is ``src.newsbot_system.NewsBot2IntegratedSystem``.
Run code from the project folder (``ITAI2373-NewsBot-Final/``) so ``config`` and ``src`` import.
"""
import logging

__version__ = "2.0.0"
logging.getLogger("newsbot2").addHandler(logging.NullHandler())
