#!/usr/bin/env python3
"""Speech stats for parakeet-dictate.

Every transcription is recorded in stats.db (SQLite, WAL). The daemon's
menu-bar item reads summaries from here, and generate_dashboard() renders
a single-file HTML dashboard (no external deps, works offline).

CLI:
  uv run python stats.py         # print summary to stdout
  uv run python stats.py open    # generate + open the HTML dashboard
"""
import datetime
import html
import os
import sqlite3
import subprocess
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "stats.db")
DASHBOARD_PATH = os.path.join(BASE_DIR, "stats.html")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS utterances (
    id INTEGER PRIMARY KEY,
    ts TEXT NOT NULL,
    day TEXT NOT NULL,
    audio_seconds REAL NOT NULL,
    transcribe_seconds REAL NOT NULL,
    words INTEGER NOT NULL,
    chars INTEGER NOT NULL,
    mode TEXT NOT NULL,
    text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_utterances_day ON utterances(day);
"""


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(_SCHEMA)
    return conn


def record(conn: sqlite3.Connection, audio_seconds: float,
           transcribe_seconds: float, mode: str, text: str):
    now = datetime.datetime.now()
    conn.execute(
        "INSERT INTO utterances"
        " (ts, day, audio_seconds, transcribe_seconds, words, chars, mode, text)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (now.isoformat(timespec="seconds"), now.strftime("%Y-%m-%d"),
         audio_seconds, transcribe_seconds, len(text.split()), len(text),
         mode, text),
    )
    conn.commit()


def _day_totals(conn, days: int):
    """[(day, words, audio_seconds, utterances)] for the last `days` days,
    zero-filled, oldest first."""
    today = datetime.date.today()
    start = today - datetime.timedelta(days=days - 1)
    rows = dict(
        (day, (w, s, n)) for day, w, s, n in conn.execute(
            "SELECT day, SUM(words), SUM(audio_seconds), COUNT(*)"
            " FROM utterances WHERE day >= ? GROUP BY day",
            (start.strftime("%Y-%m-%d"),),
        )
    )
    out = []
    for i in range(days):
        d = (start + datetime.timedelta(days=i)).strftime("%Y-%m-%d")
        w, s, n = rows.get(d, (0, 0.0, 0))
        out.append((d, w or 0, s or 0.0, n or 0))
    return out


def _streak(conn) -> int:
    days = set(d for (d,) in conn.execute(
        "SELECT DISTINCT day FROM utterances WHERE words > 0"))
    streak, d = 0, datetime.date.today()
    if d.strftime("%Y-%m-%d") not in days:  # today not over yet
        d -= datetime.timedelta(days=1)
    while d.strftime("%Y-%m-%d") in days:
        streak += 1
        d -= datetime.timedelta(days=1)
    return streak


def fmt_duration(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h {m}m"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"


def summary(conn=None) -> dict:
    own = conn is None
    conn = conn or connect()
    try:
        last7 = _day_totals(conn, 7)
        today = last7[-1]
        yesterday = last7[-2]
        week_words = sum(r[1] for r in last7)
        week_secs = sum(r[2] for r in last7)
        total_w, total_s, total_n = conn.execute(
            "SELECT COALESCE(SUM(words),0), COALESCE(SUM(audio_seconds),0),"
            " COUNT(*) FROM utterances").fetchone()
        return {
            "today_words": today[1], "today_secs": today[2], "today_n": today[3],
            "yday_words": yesterday[1], "yday_secs": yesterday[2],
            "week_words": week_words, "week_secs": week_secs,
            "total_words": total_w, "total_secs": total_s, "total_n": total_n,
            "wpm": (total_w / (total_s / 60)) if total_s else 0.0,
            "streak": _streak(conn),
        }
    finally:
        if own:
            conn.close()


def menu_lines() -> list[str]:
    """Short lines for the menu-bar dropdown."""
    s = summary()
    return [
        f"Today: {s['today_words']:,} words · {fmt_duration(s['today_secs'])}",
        f"Yesterday: {s['yday_words']:,} words · {fmt_duration(s['yday_secs'])}",
        f"Last 7 days: {s['week_words']:,} words · {fmt_duration(s['week_secs'])}",
        f"Streak: {s['streak']} day{'s' if s['streak'] != 1 else ''}",
    ]


# ---------------------------------------------------------------- dashboard

def generate_dashboard(path: str = DASHBOARD_PATH) -> str:
    conn = connect()
    try:
        s = summary(conn)
        days = _day_totals(conn, 30)
        recent = conn.execute(
            "SELECT ts, audio_seconds, words, text FROM utterances"
            " ORDER BY id DESC LIMIT 12").fetchall()
    finally:
        conn.close()

    max_w = max((r[1] for r in days), default=0) or 1
    bar_w, gap, ch_h = 24, 8, 180
    chart_w = len(days) * (bar_w + gap) - gap
    bars = []
    for i, (day, words, secs, _n) in enumerate(days):
        h = max(2, round(words / max_w * ch_h))
        x = i * (bar_w + gap)
        d = datetime.date.fromisoformat(day)
        is_today = d == datetime.date.today()
        cls = "bar today" if is_today else "bar"
        label = d.strftime("%-m/%-d")
        bars.append(
            f'<g class="{cls}" style="--i:{i}">'
            f'<rect x="{x}" y="{ch_h - h}" width="{bar_w}" height="{h}" rx="3">'
            f'<title>{label} — {words:,} words · {fmt_duration(secs)}</title></rect>'
            + (f'<text x="{x + bar_w / 2}" y="{ch_h + 16}">{label}</text>'
               if (i % 5 == len(days) % 5 or is_today) else "")
            + "</g>"
        )

    cards = [
        ("Today", f"{s['today_words']:,}", "words"),
        ("Speaking time", fmt_duration(s['today_secs']), "today"),
        ("7-day total", f"{s['week_words']:,}", "words"),
        ("Pace", f"{s['wpm']:.0f}", "words / min"),
        ("Streak", f"{s['streak']}", "days"),
        ("All time", f"{s['total_words']:,}", f"words · {s['total_n']:,} takes"),
    ]
    cards_html = "".join(
        f'<div class="card" style="--i:{i}"><span class="k">{k}</span>'
        f'<span class="v">{v}</span><span class="u">{u}</span></div>'
        for i, (k, v, u) in enumerate(cards)
    )

    recent_html = "".join(
        f'<li><span class="meta">{html.escape(ts[11:16])} · '
        f'{fmt_duration(asec)} · {w:,}w</span>'
        f'<span class="txt">{html.escape(txt[:220])}'
        f'{"…" if len(txt) > 220 else ""}</span></li>'
        for ts, asec, w, txt in recent
    ) or '<li><span class="txt">Nothing yet — tap right ⌘ and say something.</span></li>'

    stamp = datetime.datetime.now().strftime("%A, %B %-d %Y · %-I:%M %p")
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Parakeet — dictation telemetry</title>
<style>
  :root {{
    --bg: #0e0c0a; --panel: #161310; --line: #2a241d;
    --ink: #ece4d6; --dim: #8d8273; --faint: #5a5247;
    --air: #ff4f30; --amber: #ffb454;
  }}
  * {{ margin: 0; box-sizing: border-box; }}
  body {{
    background: var(--bg) radial-gradient(1100px 500px at 50% -10%, #1c1712, transparent);
    color: var(--ink); min-height: 100vh; padding: 56px 24px 80px;
    font: 15px/1.5 ui-serif, "New York", Georgia, serif;
  }}
  .wrap {{ max-width: 880px; margin: 0 auto; }}
  @keyframes rise {{ from {{ opacity: 0; transform: translateY(10px); }} to {{ opacity: 1; transform: none; }} }}
  @keyframes grow {{ from {{ transform: scaleY(0); }} to {{ transform: scaleY(1); }} }}
  @keyframes blink {{ 0%,100% {{ opacity: 1; }} 50% {{ opacity: .25; }} }}
  header {{ animation: rise .5s ease both; display: flex; align-items: baseline; gap: 14px; flex-wrap: wrap; }}
  .onair {{
    font: 600 11px/1 ui-monospace, "SF Mono", Menlo, monospace; letter-spacing: .22em;
    color: var(--air); border: 1px solid color-mix(in srgb, var(--air) 45%, transparent);
    padding: 5px 9px 4px 22px; border-radius: 999px; position: relative; white-space: nowrap;
  }}
  .onair::before {{
    content: ""; position: absolute; left: 9px; top: 50%; translate: 0 -50%;
    width: 6px; height: 6px; border-radius: 50%; background: var(--air);
    box-shadow: 0 0 8px var(--air); animation: blink 2.4s ease infinite;
  }}
  h1 {{ font-size: 34px; font-weight: 600; letter-spacing: -.01em; }}
  .stamp {{ color: var(--dim); font-style: italic; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; margin: 34px 0; }}
  .card {{
    background: var(--panel); border: 1px solid var(--line); border-radius: 10px;
    padding: 16px 18px 14px; display: flex; flex-direction: column; gap: 2px;
    animation: rise .5s ease both; animation-delay: calc(60ms + var(--i) * 50ms);
  }}
  .card .k {{ font: 500 10px/1 ui-monospace, "SF Mono", monospace; letter-spacing: .18em; text-transform: uppercase; color: var(--faint); }}
  .card .v {{ font: 600 30px/1.2 ui-monospace, "SF Mono", Menlo, monospace; color: var(--amber); font-variant-numeric: tabular-nums; }}
  .card:first-child .v {{ color: var(--air); }}
  .card .u {{ color: var(--dim); font-size: 12.5px; }}
  section h2 {{
    font: 500 11px/1 ui-monospace, "SF Mono", monospace; letter-spacing: .22em;
    text-transform: uppercase; color: var(--faint); margin: 38px 0 14px;
    display: flex; align-items: center; gap: 12px;
  }}
  section h2::after {{ content: ""; flex: 1; height: 1px; background: var(--line); }}
  .chart {{ overflow-x: auto; padding-bottom: 4px; animation: rise .6s .25s ease both; }}
  .chart svg {{ display: block; }}
  .bar rect {{ fill: #4a3f30; transform-origin: bottom; animation: grow .5s ease both; animation-delay: calc(.3s + var(--i) * 14ms); transition: fill .15s; }}
  .bar:hover rect {{ fill: var(--amber); }}
  .bar.today rect {{ fill: var(--air); }}
  .bar text {{ fill: var(--faint); font: 10px ui-monospace, "SF Mono", monospace; text-anchor: middle; }}
  ul.recent {{ list-style: none; display: flex; flex-direction: column; }}
  ul.recent li {{
    padding: 11px 2px; border-bottom: 1px solid var(--line); display: flex; gap: 16px;
    align-items: baseline; animation: rise .5s ease both; animation-delay: calc(.35s + var(--i, 0) * 0ms);
  }}
  .recent .meta {{ font: 11px ui-monospace, "SF Mono", monospace; color: var(--faint); white-space: nowrap; }}
  .recent .txt {{ color: var(--dim); font-style: italic; }}
  footer {{ margin-top: 44px; color: var(--faint); font-size: 12.5px; font-style: italic; }}
</style></head><body><div class="wrap">
<header>
  <span class="onair">ON AIR</span>
  <h1>Parakeet</h1>
  <span class="stamp">{stamp}</span>
</header>
<div class="cards">{cards_html}</div>
<section><h2>Words per day — last 30 days</h2>
<div class="chart"><svg width="{chart_w}" height="{ch_h + 24}" viewBox="0 0 {chart_w} {ch_h + 24}">{''.join(bars)}</svg></div>
</section>
<section><h2>Recent takes</h2><ul class="recent">{recent_html}</ul></section>
<footer>Local only — read from stats.db · regenerate from the 🎙 menu or <code>uv run python stats.py open</code></footer>
</div></body></html>"""
    with open(path, "w") as f:
        f.write(page)
    return path


def open_dashboard():
    subprocess.run(["open", generate_dashboard()], timeout=5)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "open":
        open_dashboard()
    else:
        s = summary()
        print(f"Today:     {s['today_words']:,} words · {fmt_duration(s['today_secs'])} · {s['today_n']} takes")
        print(f"Yesterday: {s['yday_words']:,} words · {fmt_duration(s['yday_secs'])}")
        print(f"7 days:    {s['week_words']:,} words · {fmt_duration(s['week_secs'])}")
        print(f"All time:  {s['total_words']:,} words · {fmt_duration(s['total_secs'])} · {s['total_n']:,} takes")
        print(f"Pace:      {s['wpm']:.0f} wpm · streak {s['streak']}d")
