"""Report generation: save analysis results as CSV, JSON or a Markdown report."""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    if isinstance(o, (set, tuple)):
        return list(o)
    if isinstance(o, pd.DataFrame):
        return o.to_dict(orient="records")
    return str(o)


def export_csv(df, path, columns=None):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    (df[columns] if columns else df).to_csv(p, index=False)
    return p


def export_json(obj, path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, default=_jsonable), encoding="utf-8")
    return p


def markdown_report(title, sections, disclaimer=None):
    """Build a Markdown report. ``sections`` is a list of ``(heading, content)`` where content is a
    string, a list of bullet strings, a dict, or a DataFrame."""
    lines = [f"# {title}", f"_Generated {datetime.now():%Y-%m-%d %H:%M}_", ""]
    for head, content in sections:
        lines.append(f"## {head}")
        if isinstance(content, pd.DataFrame):
            lines.append(content.to_markdown() if _has_tabulate() else "```\n" + content.to_string() + "\n```")
        elif isinstance(content, dict):
            lines += [f"- **{k}:** {v}" for k, v in content.items()]
        elif isinstance(content, (list, tuple)):
            lines += [f"- {x}" for x in content]
        else:
            lines.append(str(content))
        lines.append("")
    if disclaimer:
        lines.append(f"*{disclaimer}*")
    return "\n".join(lines)


def export_markdown(title, sections, path, disclaimer=None):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(markdown_report(title, sections, disclaimer), encoding="utf-8")
    return p


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False
