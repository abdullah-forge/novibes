"""The verdict as images: badge.svg (shields-style, for a README) and card.svg (a share card).

verdict.py and llm.py write them next to VERDICT.md; every number on them is in verdict.json. Fonts are the
viewer's own sans-serif, so widths are estimated.
"""
from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

COLOR = {"SHIP": "#2e7d32", "DON'T SHIP": "#c62828", "INCONCLUSIVE": "#8a5a00"}
FONT = "Verdana,DejaVu Sans,Arial,sans-serif"


def lines(v: dict) -> tuple[str, str, str]:
    """(the test score, what it is compared with, the gates line), the way VERDICT.md states them."""
    t, m = v.get("test") or {}, v["metric"]
    if "model" in t:  # tabular
        s, d = t["model"], t["dummy"]
        score, versus = f"{m} on test: {s['score']} [{s['ci'][0]}, {s['ci'][1]}]", f"dummy: {d['score']} [{d['ci'][0]}, {d['ci'][1]}]"
    elif "tuned" in t:  # llm
        score = f"{m} on test: {t['tuned'][0]} [{t['tuned'][1]}, {t['tuned'][2]}]"
        versus = f"base model: {t['base'][0]}, gain {t['gain'][0]:+} [{t['gain'][1]:+}, {t['gain'][2]:+}]"
    else:
        score, versus = "test set still sealed" if not t else "the test set could not be scored", \
            "an attack failed or a gate is open" if not t else ""
    gates = v.get("gates", [])
    said = (f"{sum(g['pass'] for g in gates)}/{len(gates)} gates passed, test opened {v.get('opened', 0)}x, "
            f"{len(v.get('waivers', []))} waiver(s)")
    return score, versus, said


def width(text: str, size: float) -> int:
    # shortcut: an average glyph width of 0.62 em; measure real fonts if badges get clipped
    return int(len(text) * size * 0.62) + 12


def badge(v: dict) -> str:
    t = v.get("test") or {}
    right = v["ruling"] + (f" | {v['metric']} {t['model']['score']}" if "model" in t else
                           f" | {v['metric']} {t['tuned'][0]}" if "tuned" in t else "")
    left = "Reviewer 2"
    a, b = width(left, 11), width(right, 11)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{a + b}" height="20" role="img" '
            f'aria-label="{escape(left)}: {escape(right)}">'
            f'<title>{escape(left)}: {escape(right)}</title>'
            f'<rect width="{a}" height="20" fill="#555"/>'
            f'<rect x="{a}" width="{b}" height="20" fill="{COLOR[v["ruling"]]}"/>'
            f'<g fill="#fff" font-family="{FONT}" font-size="11">'
            f'<text x="6" y="14">{escape(left)}</text><text x="{a + 6}" y="14">{escape(right)}</text></g></svg>\n')


def card(v: dict) -> str:
    score, versus, said = lines(v)
    c = COLOR[v["ruling"]]
    w = max(520, max(width(x, 14) for x in (score, versus, said)) + 32)
    rows = [(f"Reviewer 2: {v['ruling']}", 22, "bold", "#111", 42), (score, 15, "normal", "#111", 76),
            (versus, 14, "normal", "#333", 100), (said, 13, "normal", "#333", 124),
            ("novibes: every number comes from the receipts", 11, "normal", "#777", 152)]
    text = "".join(f'<text x="24" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}">{escape(s)}</text>'
                   for s, size, weight, fill, y in rows if s)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="170" role="img" '
            f'aria-label="Reviewer 2: {escape(v["ruling"])}. {escape(score)}">'
            f'<title>Reviewer 2: {escape(v["ruling"])}</title>'
            f'<rect x="1" y="1" width="{w - 2}" height="168" rx="10" fill="#fff" stroke="{c}" stroke-width="2"/>'
            f'<rect x="1" y="1" width="8" height="168" rx="4" fill="{c}"/>'
            f'<g font-family="{FONT}">{text}</g></svg>\n')


def write(ws: Path, v: dict) -> list[Path]:
    out = [ws / "09-verdict" / "badge.svg", ws / "09-verdict" / "card.svg"]
    out[0].write_text(badge(v), encoding="utf-8")
    out[1].write_text(card(v), encoding="utf-8")
    return out

