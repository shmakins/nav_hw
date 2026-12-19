"""Finds problem sections in gnss_result.csv and draws a chart.

Input:  gnss_result.csv (line;utc;timestamp;latitude_deg;longitude_deg;status)
Output: gnss_issues.csv — gaps, unusable messages, suspicious intervals
                          and points, time errors;
        gnss_plot.svg   — trajectory and position over time with problem
                          sections highlighted.

Suspicious points are NOT removed — they are only marked.
"""

import csv
import sys
from datetime import datetime
from math import cos, radians, sqrt
from statistics import median

M_PER_DEG = 111320          # metres per degree of latitude (approx.)
MAX_DT_FOR_JUMP_S = 2.0     # jumps are checked only for intervals <= 2 s
MAX_SPEED_MPS = 3.0         # speed above this — suspicious interval

ISSUE_COLUMNS = ["type", "from_line", "to_line", "from_time", "to_time",
                 "dt_s", "distance_m", "speed_mps", "details"]


# ---------------------------------------------------------------- reading

def read_results(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter=";"):
            rows.append({
                "line": int(r["line"]),
                "time": datetime.fromisoformat(r["timestamp"]) if r["timestamp"] else None,
                "lat": float(r["latitude_deg"]) if r["latitude_deg"] else None,
                "lon": float(r["longitude_deg"]) if r["longitude_deg"] else None,
                "status": r["status"],
            })
    return rows


def add_local_xy(points: list[dict]) -> None:
    """Adds east/north (m) relative to the first usable point."""
    lat0, lon0 = points[0]["lat"], points[0]["lon"]
    for p in points:
        p["east"] = (p["lon"] - lon0) * M_PER_DEG * cos(radians(lat0))
        p["north"] = (p["lat"] - lat0) * M_PER_DEG


def fmt_time(t: datetime | None) -> str:
    return t.strftime("%H:%M:%S") if t else ""


def issue(kind, a=None, b=None, dt="", dist="", speed="", details="") -> dict:
    return {"type": kind,
            "from_line": a["line"] if a else "", "to_line": b["line"] if b else "",
            "from_time": fmt_time(a["time"]) if a else "",
            "to_time": fmt_time(b["time"]) if b else "",
            "dt_s": dt, "distance_m": dist, "speed_mps": speed, "details": details}


# ---------------------------------------------------------------- analysis

def find_gaps(rows: list[dict]) -> tuple[list[dict], float]:
    """Gaps between received messages.

    Every log line is a message that ARRIVED (even if it is unusable). So:
      * UNUSABLE — the message arrived but is unusable (status != OK);
      * MISSING  — between two received messages with known time some slots
                   are missing and are not filled by lines without time
                   (e.g. CHECKSUM_ERROR) — those messages never arrived.
    The message period is estimated as the median interval between
    neighbouring messages with known time.
    """
    issues = []
    timed = [r for r in rows if r["time"] is not None]
    dts = [(b["time"] - a["time"]).total_seconds() for a, b in zip(timed, timed[1:])]
    period = median([d for d in dts if d > 0]) if any(d > 0 for d in dts) else 1.0

    for r in rows:
        if r["status"] != "OK":
            issues.append(issue("UNUSABLE", r, r, details=f"надійшло, але {r['status']}"))

    for a, b in zip(timed, timed[1:]):
        dt = (b["time"] - a["time"]).total_seconds()
        slots = round(dt / period) - 1                       # how many should be in between
        untimed_between = sum(1 for r in rows
                              if a["line"] < r["line"] < b["line"] and r["time"] is None)
        missing = slots - untimed_between
        if missing > 0:
            issues.append(issue("MISSING", a, b, dt=dt,
                                details=f"не надійшло ~{missing} повідомл. (період {period:g} с)"))
    return issues, period


def find_jumps(points: list[dict]) -> list[dict]:
    """Jumps between neighbouring usable points at most 2 s apart."""
    issues = []
    suspicious_pairs = []
    for a, b in zip(points, points[1:]):
        dt = (b["time"] - a["time"]).total_seconds()
        if dt <= 0:
            issues.append(issue("TIME_ERROR", a, b, dt=dt,
                                details="нульова або від'ємна різниця часу"))
            continue
        if dt > MAX_DT_FOR_JUMP_S:
            continue
        dist = sqrt((b["east"] - a["east"]) ** 2 + (b["north"] - a["north"]) ** 2)
        speed = dist / dt
        if speed > MAX_SPEED_MPS:
            issues.append(issue("SUSPICIOUS_JUMP", a, b, dt=dt, dist=round(dist, 3),
                                speed=round(speed, 3),
                                details=f"швидкість > {MAX_SPEED_MPS:g} м/с"))
            suspicious_pairs.append((a, b))

    # Which point to blame: if a point belongs to two suspicious intervals in
    # a row (a jump out and back), it is the culprit; otherwise blame the end
    # point of the interval (it is the one that "jumped" from the previous one).
    count = {}
    for a, b in suspicious_pairs:
        count[a["line"]] = count.get(a["line"], 0) + 1
        count[b["line"]] = count.get(b["line"], 0) + 1
    for a, b in suspicious_pairs:
        culprit = a if count[a["line"]] > 1 else b
        if not culprit.get("suspicious"):
            culprit["suspicious"] = True
            issues.append(issue("SUSPICIOUS_POINT", culprit, culprit,
                                details=f"east={culprit['east']:.2f} м, "
                                        f"north={culprit['north']:.2f} м"))
    return issues


# ---------------------------------------------------------------- chart (SVG)

INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
SERIES, CRITICAL, WARNING, MISSING_FILL = "#257de0", "#dc3c3d", "#fbb315", "#d9d9d9"


def nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    span = hi - lo
    raw = span / n
    mag = 10 ** __import__("math").floor(__import__("math").log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=raw)
    first = __import__("math").ceil(lo / step) * step
    ticks, t = [], first
    while t <= hi + 1e-9:
        ticks.append(round(t, 10))
        t += step
    return ticks


def panel(x0, y0, w, h, xlo, xhi, ylo, yhi, title, xlabel, ylabel, xfmt=str):
    """Returns (svg_parts, sx, sy) — the panel frame and scaling functions."""
    sx = lambda v: x0 + (v - xlo) / (xhi - xlo) * w
    sy = lambda v: y0 + h - (v - ylo) / (yhi - ylo) * h
    out = [f'<text x="{x0}" y="{y0 - 14}" font-size="14" font-weight="600" fill="{INK}">{title}</text>']
    for t in nice_ticks(ylo, yhi):
        out.append(f'<line x1="{x0}" x2="{x0 + w}" y1="{sy(t):.1f}" y2="{sy(t):.1f}" stroke="{GRID}"/>')
        out.append(f'<text x="{x0 - 6}" y="{sy(t) + 4:.1f}" font-size="11" text-anchor="end" fill="{INK2}">{t:g}</text>')
    for t in nice_ticks(xlo, xhi, 6):
        out.append(f'<text x="{sx(t):.1f}" y="{y0 + h + 16}" font-size="11" text-anchor="middle" fill="{INK2}">{xfmt(t)}</text>')
    out.append(f'<line x1="{x0}" x2="{x0 + w}" y1="{y0 + h}" y2="{y0 + h}" stroke="{AXIS}"/>')
    out.append(f'<text x="{x0 + w / 2}" y="{y0 + h + 34}" font-size="12" text-anchor="middle" fill="{INK2}">{xlabel}</text>')
    out.append(f'<text transform="translate({x0 - 44},{y0 + h / 2}) rotate(-90)" font-size="12" '
               f'text-anchor="middle" fill="{INK2}">{ylabel}</text>')
    return out, sx, sy


def padded(lo, hi, min_span):
    if hi - lo < min_span:
        mid = (lo + hi) / 2
        lo, hi = mid - min_span / 2, mid + min_span / 2
    pad = (hi - lo) * 0.08
    return lo - pad, hi + pad


def draw_line(points, sx, sy, xkey, ykey, gap_s):
    """Line through usable points; dashed across gaps > gap_s."""
    out = []
    for a, b in zip(points, points[1:]):
        dt = (b["time"] - a["time"]).total_seconds()
        bad = a.get("suspicious") or b.get("suspicious")
        color = CRITICAL if bad else (AXIS if dt > gap_s else SERIES)
        dash = ' stroke-dasharray="4 4"' if dt > gap_s or bad else ""
        out.append(f'<line x1="{sx(xkey(a)):.1f}" y1="{sy(ykey(a)):.1f}" x2="{sx(xkey(b)):.1f}" '
                   f'y2="{sy(ykey(b)):.1f}" stroke="{color}" stroke-width="2"{dash}/>')
    for p in points:
        c = CRITICAL if p.get("suspicious") else SERIES
        r = 6 if p.get("suspicious") else 4
        out.append(f'<circle cx="{sx(xkey(p)):.1f}" cy="{sy(ykey(p)):.1f}" r="{r}" fill="{c}" '
                   f'stroke="{SURFACE}" stroke-width="2"><title>рядок {p["line"]} · '
                   f'{fmt_time(p["time"])} · E {p["east"]:.2f} м, N {p["north"]:.2f} м</title></circle>')
        if p.get("suspicious"):
            x = sx(xkey(p))
            right_side = x > 600          # near the right edge — label on the left
            out.append(f'<text x="{x - 10 if right_side else x + 10:.1f}" y="{sy(ykey(p)) - 10:.1f}" '
                       f'font-size="11" text-anchor="{"end" if right_side else "start"}" '
                       f'fill="{INK}">⚠ рядок {p["line"]}: підозрілий стрибок</text>')
    return out


def make_svg(rows, points, gap_issues, period) -> str:
    W, H = 900, 640
    t0 = points[0]["time"]
    secs = lambda t: (t - t0).total_seconds()
    timed = [r for r in rows if r["time"] is not None]
    gap_s = period * 1.5
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
             f'font-family="-apple-system, Helvetica, Arial, sans-serif">',
             f'<rect width="{W}" height="{H}" fill="{SURFACE}"/>']

    # Panel 1: trajectory in plan view (east, north).
    e = [p["east"] for p in points]; n = [p["north"] for p in points]
    xlo, xhi = padded(min(e), max(e), 10)
    ylo, yhi = padded(min(n), max(n), 10)
    p1, sx, sy = panel(80, 50, 780, 190, xlo, xhi, ylo, yhi,
                       "Траєкторія (придатні точки)", "east, м", "north, м", lambda v: f"{v:g}")
    parts += p1
    parts += draw_line(points, sx, sy, lambda p: p["east"], lambda p: p["north"], gap_s)

    # Panel 2: east over time, with gaps highlighted.
    tmin = min(secs(r["time"]) for r in timed); tmax = max(secs(r["time"]) for r in timed)
    xlo, xhi = tmin - 1, tmax + 1
    ylo, yhi = padded(min(e), max(e), 10)
    fmt_t = lambda v: fmt_time(t0 + (__import__("datetime").timedelta(seconds=v)))
    p2, sx, sy = panel(80, 330, 780, 220, xlo, xhi, ylo, yhi,
                       "Положення на схід у часі", "час UTC", "east, м", fmt_t)
    band_parts = []
    line_time = {r["line"]: r["time"] for r in rows}
    for g in gap_issues:
        if g["type"] == "MISSING":
            a = secs(line_time[g["from_line"]]) + period / 2
            b = secs(line_time[g["to_line"]]) - period / 2
            band_parts.append(f'<rect x="{sx(a):.1f}" y="330" width="{sx(b) - sx(a):.1f}" height="220" '
                              f'fill="{MISSING_FILL}" opacity="0.5"/>')
            band_parts.append(f'<text x="{(sx(a) + sx(b)) / 2:.1f}" y="348" font-size="11" '
                              f'text-anchor="middle" fill="{INK}">повідомлення не надійшли '
                              f'({g["from_time"]}–{g["to_time"]})</text>')
    # Unusable messages: a band in their slot. A line without time goes between its neighbours.
    for i, r in enumerate(rows):
        if r["status"] == "OK":
            continue
        t = r["time"]
        if t is None:
            prev = next((x["time"] for x in reversed(rows[:i]) if x["time"]), None)
            nxt = next((x["time"] for x in rows[i + 1:] if x["time"]), None)
            if prev is None or nxt is None:
                continue
            t = prev + (nxt - prev) / 2
        s = secs(t)
        band_parts.append(f'<rect x="{sx(s - period / 2):.1f}" y="330" width="{sx(s + period / 2) - sx(s - period / 2):.1f}" '
                          f'height="220" fill="{WARNING}" opacity="0.35"><title>рядок {r["line"]}: '
                          f'{r["status"]}</title></rect>')
        band_parts.append(f'<text x="{sx(s):.1f}" y="{368 + 14 * (i % 2)}" font-size="10" '
                          f'text-anchor="middle" fill="{INK}">р.{r["line"]} {r["status"]}</text>')
    parts += band_parts + p2  # bands go under lines and axes
    parts += draw_line(points, sx, sy, lambda p: secs(p["time"]), lambda p: p["east"], gap_s)

    # Legend.
    lx, ly = 80, 600
    legend = [(SERIES, "circle", "придатна точка"),
              (CRITICAL, "circle", "підозріла точка (> 3 м/с)"),
              (WARNING, "rect", "надійшло, але непридатне"),
              (MISSING_FILL, "rect", "повідомлення не надійшли")]
    for c, shape, label in legend:
        if shape == "circle":
            parts.append(f'<circle cx="{lx + 6}" cy="{ly}" r="5" fill="{c}"/>')
        else:
            parts.append(f'<rect x="{lx}" y="{ly - 6}" width="12" height="12" fill="{c}" opacity="0.7"/>')
        parts.append(f'<text x="{lx + 18}" y="{ly + 4}" font-size="12" fill="{INK2}">{label}</text>')
        lx += 200
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------- main

def main(path: str = "gnss_result.csv", issues_path: str = "gnss_issues.csv",
         svg_path: str = "gnss_plot.svg"):
    rows = read_results(path)
    points = [r for r in rows if r["status"] == "OK"]   # unusable rows are not in the trajectory
    if not points:
        print("Немає придатних точок.")
        return
    add_local_xy(points)

    gap_issues, period = find_gaps(rows)
    jump_issues = find_jumps(points)
    issues = gap_issues + jump_issues

    with open(issues_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ISSUE_COLUMNS, delimiter=";", lineterminator="\n")
        w.writeheader()
        w.writerows(issues)

    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(make_svg(rows, points, gap_issues, period))

    for i in issues:
        span = (f"рядок {i['from_line']}" if i["from_line"] == i["to_line"]
                else f"рядки {i['from_line']}→{i['to_line']}")
        extra = f", {i['speed_mps']} м/с" if i["speed_mps"] != "" else ""
        print(f"{i['type']:16} {span:14} {i['from_time']}–{i['to_time']}  {i['details']}{extra}")
    print(f"Збережено: {issues_path}, {svg_path}")


if __name__ == "__main__":
    main(*sys.argv[1:])
