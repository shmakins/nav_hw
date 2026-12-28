# HW01 — GNSS NMEA log analysis

## Requirements

Python 3.10+. Standard library only — nothing to install.

## How to run

Run from this directory, in order (`plot.py` reads the output of `main.py`):

```sh
python3 main.py   # parse the log    -> gnss_result.csv
python3 plot.py   # analyse and plot -> gnss_issues.csv, gnss_plot.svg
```

## Input

`gnss_log.txt` — NMEA 0183 log, one sentence per line.

## Artifacts

| File | Produced by | Contents |
|---|---|---|
| `gnss_result.csv` | `main.py` | One row per log line: `line;utc;timestamp;latitude_deg;longitude_deg;status`. Status is `OK` or the rejection reason (`CHECKSUM_ERROR`, `NO_FIX`, `NOT_GGA`, `INVALID_TIME`, `INVALID_QUALITY`, `INVALID_COORDS`, `EMPTY_LINE`). Untrusted fields are left empty, never 0. |
| `gnss_issues.csv` | `plot.py` | Problem list: `UNUSABLE` (arrived but rejected), `MISSING` (never arrived), `SUSPICIOUS_JUMP` (speed > 3 m/s between usable points ≤ 2 s apart), `SUSPICIOUS_POINT`, `TIME_ERROR` (zero or negative time step). |
| `gnss_plot.svg` | `plot.py` | Trajectory (east/north, m) and east-over-time chart with unusable messages, missing messages and suspicious points highlighted. Open in a browser. |

Only `OK` rows are used for the trajectory; suspicious points are marked, not
removed.

`conclusion.md` — written conclusions for the assignment
