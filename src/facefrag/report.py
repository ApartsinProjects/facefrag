"""A single web page that shows the photographs in order of stability. It holds the pictures themselves and loads nothing."""
import base64
import html
import io
from pathlib import Path

import numpy as np

STYLE = """
:root{color-scheme:light dark;--bg:#fff;--ink:#1c2430;--soft:#5b6675;--line:#d9dee5;--good:#1b7f4d;--weak:#b3401f;--bar:#4878b8}
@media(prefers-color-scheme:dark){:root{--bg:#14181e;--ink:#e8ecf1;--soft:#a3adba;--line:#333b46;--good:#5cc791;--weak:#f0906f;--bar:#7da7dd}}
body{font:16px/1.5 system-ui,sans-serif;background:var(--bg);color:var(--ink);max-width:1100px;margin:0 auto;padding:24px 16px}
h1{font-size:1.6rem;margin:0 0 4px}h2{font-size:1.1rem;margin:32px 0 8px;overflow-wrap:anywhere}p{max-width:70ch;color:var(--soft)}
ol{list-style:none;padding:0;margin:0;display:grid;grid-template-columns:repeat(auto-fill,minmax(140px,1fr));gap:12px}
li{border:1px solid var(--line);border-radius:8px;padding:10px;font-size:.85rem;overflow-wrap:anywhere}
li.best{border:2px solid var(--good)}img{width:112px;height:112px;display:block;margin:0 auto 8px;border-radius:4px}
.bar{height:6px;background:var(--line);border-radius:3px;margin:4px 0}.bar i{display:block;height:100%;background:var(--bar);border-radius:3px}
b.best{color:var(--good)}b.weak{color:var(--weak)}span{color:var(--soft)}
"""


def _picture(pixels):
    from PIL import Image
    buffer = io.BytesIO()
    Image.fromarray(np.asarray(pixels, dtype=np.uint8)).save(buffer, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def _card(k, paths, pictures, q, pct, low, best, quality, label):
    extra = "" if quality is None else f"<br>quality {quality[k]:.3f}"
    marks = ('<b class="best">' + label + '</b><br>' if best[k] else "") + ('<b class="weak">Weakest fifth</b><br>' if low[k] else "")
    return (f'<li{" class=best" if best[k] else ""}><img alt="" src="{_picture(pictures[k])}">{marks}{html.escape(Path(paths[k]).name)}'
            f'<div class="bar"><i style="width:{pct[k]:.0f}%"></i></div><span>percentile {pct[k]:.0f}<br>score {q[k]:.6f}{extra}</span></li>')


def write_report(path, paths, pictures, q, pct, low, person=None, quality=None, choice=None):
    """Write the page. pictures: N x H x W x 3 bytes. person: one label per picture, to rank each person's photographs apart.
    quality, choice: with person, the quality scores and the blend that then decides the order and the best photograph."""
    q, best = np.asarray(q), np.zeros(len(q), dtype=bool)
    key, label, rule = (q, "Most stable", "the most stable first") if choice is None else (
        np.asarray(choice), "Best choice", "the best choice first, by stability and face quality together")
    order = np.argsort(-key, kind="stable")
    if person is None:
        groups = [("All photographs", order)]
    else:
        from .scoring import best_per_person
        best, person = best_per_person(key, person), np.asarray(person)
        groups = [(Path(p).name, order[person[order] == p]) for p in dict.fromkeys(person.tolist())]
    sections = "".join(f"<h2>{html.escape(name)} <span>({len(members)})</span></h2><ol>"
                       + "".join(_card(k, paths, pictures, q, pct, low, best, quality, label) for k in members) + "</ol>" for name, members in groups)
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>facefrag report</title><style>{STYLE}</style></head><body>
<h1>facefrag report</h1>
<p>{len(q)} photographs, {rule}. A more stable photograph is harder to attack with small, invisible pixel changes.
The bar shows the stability position among all photographs in this report. Scores rank photographs; no score means "safe".</p>
<p>This page contains the photographs. Share it only with people who may see them.</p>
{sections}</body></html>
"""
    Path(path).write_text(page, encoding="utf-8")
