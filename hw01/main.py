"""
NMEA 0183 protocol
==================

NMEA 0183 is a text (ASCII) protocol that GNSS receivers use to output
navigation data. Each message ("sentence") is a separate line:

    $<talker><type>,<field1>,<field2>,...,<fieldN>*<CS><CR><LF>

    $        — start of the sentence;
    talker   — 2 characters, data source: GP — GPS, GL — GLONASS,
               GA — Galileo, GB/BD — BeiDou, GN — combined (several systems);
    type     — 3 characters, sentence type: GGA, RMC, GSA, GSV, VTG, etc.;
    ,        — field separator; an empty field (",,") means no data;
    *        — end of the payload, the checksum follows;
    CS       — 2 hex digits (00–FF);
    <CR><LF> — end of line. A sentence is at most 82 characters long.

Checksum — XOR of the codes of all characters between '$' and '*' ('$' and
'*' themselves are excluded), written as two hex digits.

Example GGA sentence (position and fix quality):

    $GNGGA,120000.00,5000.0000,N,03000.0000,E,1,08,0.9,100.0,M,30.0,M,,*74

    120000.00   — UTC time, hhmmss.ss (12:00:00.00);
    5000.0000,N — latitude ddmm.mmmm, hemisphere N/S (50°00.0000' N);
    03000.0000,E— longitude dddmm.mmmm, hemisphere E/W (30°00.0000' E);
    1           — fix quality: 0 — none, 1 — GPS, 2 — DGPS,
                  4 — RTK fixed, 5 — RTK float;
    08          — number of satellites used in the solution;
    0.9         — HDOP (horizontal dilution of precision);
    100.0,M     — antenna altitude above mean sea level, metres;
    30.0,M      — geoid height above the WGS-84 ellipsoid, metres;
    ,           — age of differential corrections and base station ID (empty);
    *74         — checksum.
"""

import csv
import sys
from datetime import datetime


def nmea_checksum_ok(line: str) -> bool:
    """Checks the NMEA checksum: XOR of all characters between '$' and '*'."""
    line = line.strip()
    if not line.startswith("$") or "*" not in line:
        return False

    body, _, given = line[1:].partition("*")
    given = given[:2]
    if len(given) != 2:
        return False

    calc = 0
    for ch in body:
        calc ^= ord(ch)

    try:
        return calc == int(given, 16)
    except ValueError:
        return False


def nmea_to_degrees(value: str, hemisphere: str, deg_digits: int) -> float | None:
    """Converts an NMEA coordinate (ddmm.mmmm / dddmm.mmmm) to decimal degrees.

    Decimal degrees = whole degrees + minutes / 60; negative for S and W.
    Example: 5000.0000,N -> 50° 0' -> 50.000000°.
    deg_digits — number of degree digits: 2 for latitude, 3 for longitude.
    An empty or invalid coordinate gives None, not 0: 0° is a real place
    (equator / prime meridian), so a zero would corrupt the data.
    """
    valid_hemi = "NS" if deg_digits == 2 else "EW"
    if not value or hemisphere not in valid_hemi or len(hemisphere) != 1:
        return None

    int_part = value.split(".")[0]
    if len(int_part) != deg_digits + 2 or not int_part.isdigit():
        return None

    try:
        degrees = int(value[:deg_digits])
        minutes = float(value[deg_digits:])
    except ValueError:
        return None

    if not 0 <= minutes < 60:
        return None
    result = degrees + minutes / 60
    if result > (90 if deg_digits == 2 else 180):
        return None

    return -result if hemisphere in "SW" else result


# GGA fields after "$xxGGA" (indexes after split(",")[1:]):
GGA_FIELDS = ["time", "lat", "lat_hemi", "lng", "lng_hemi", "quality",
              "sat_num", "hdop", "height", "height_units"]

# GGA carries only the time of day, no date: the date of the log is set here
# (or passed as the 3rd command-line argument).
LOG_DATE = "2026-12-02"

# Row statuses, in the order they are checked: the first one that applies wins.
STATUS_OK = "OK"
STATUS_EMPTY = "EMPTY_LINE"
STATUS_CHECKSUM = "CHECKSUM_ERROR"
STATUS_NOT_GGA = "NOT_GGA"
STATUS_BAD_TIME = "INVALID_TIME"
STATUS_BAD_QUALITY = "INVALID_QUALITY"
STATUS_NO_FIX = "NO_FIX"
STATUS_BAD_COORDS = "INVALID_COORDS"


def parse_int(value: str) -> int | None:
    return int(value) if value.isdigit() else None


def parse_float(value: str) -> float | None:
    try:
        return float(value)
    except ValueError:
        return None


def nmea_time_to_iso(time: str, date: str) -> str | None:
    """'120001.00' + '2026-12-02' -> '2026-12-02T12:00:01' (None if invalid)."""
    try:
        dt = datetime.strptime(f"{date} {time}",
                               "%Y-%m-%d %H%M%S.%f" if "." in time else "%Y-%m-%d %H%M%S")
    except ValueError:
        return None
    return dt.isoformat()


def process_line(line_no: int, line: str, date: str = LOG_DATE) -> dict:
    """Parses one log line and returns the result row for the CSV.

    Result keys: line_no, time, datetime, lat, lng, quality, sat_num, hdop,
    status. Only a row with status OK is usable for the trajectory.
    A field that is not trusted stays None (an empty CSV cell), never 0:
      * CHECKSUM_ERROR — the line is corrupted, so no field is reported;
      * NO_FIX — time is reported, coordinates are not (they are not a fix).
    """
    row = {"line_no": line_no, "time": None, "datetime": None, "lat": None,
           "lng": None, "quality": None, "sat_num": None, "hdop": None,
           "status": STATUS_OK}

    if not line:
        row["status"] = STATUS_EMPTY
        return row
    if not nmea_checksum_ok(line):
        row["status"] = STATUS_CHECKSUM
        return row

    parts = line[1:].partition("*")[0].split(",")
    if not parts[0].endswith("GGA"):
        row["status"] = STATUS_NOT_GGA
        return row

    fields = dict(zip(GGA_FIELDS, parts[1:]))

    row["time"] = fields.get("time") or None
    row["datetime"] = nmea_time_to_iso(fields.get("time", ""), date)
    if row["datetime"] is None:
        row["status"] = STATUS_BAD_TIME
        return row

    row["quality"] = parse_int(fields.get("quality", ""))
    row["sat_num"] = parse_int(fields.get("sat_num", ""))
    row["hdop"] = parse_float(fields.get("hdop", ""))
    if row["quality"] is None:
        row["status"] = STATUS_BAD_QUALITY
        return row
    if row["quality"] == 0:
        row["status"] = STATUS_NO_FIX
        return row

    lat = nmea_to_degrees(fields.get("lat", ""), fields.get("lat_hemi", ""), 2)
    lng = nmea_to_degrees(fields.get("lng", ""), fields.get("lng_hemi", ""), 3)
    if lat is None or lng is None:
        row["status"] = STATUS_BAD_COORDS
        return row

    row["lat"], row["lng"] = lat, lng
    return row


CSV_HEADER = ["line", "utc", "timestamp", "latitude_deg", "longitude_deg", "status"]


def to_csv_row(row: dict) -> list:
    """Values for CSV_HEADER columns — None becomes an empty cell."""
    cols = ["line_no", "time", "datetime", "lat", "lng", "status"]
    return ["" if row[c] is None else row[c] for c in cols]


def main(path: str = "gnss_log.txt", out_path: str = "gnss_result.csv",
         date: str = LOG_DATE) -> None:
    with open(path, encoding="ascii", errors="replace") as f:
        rows = [process_line(n, line.strip(), date)
                for n, line in enumerate(f, start=1)]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=";", lineterminator="\n")
        writer.writerow(CSV_HEADER)
        writer.writerows(to_csv_row(r) for r in rows)

    # The trajectory is built only from usable rows.
    trajectory = [(r["datetime"], r["lat"], r["lng"])
                  for r in rows if r["status"] == STATUS_OK]

    rejected = [r for r in rows if r["status"] != STATUS_OK]
    print(f"Total rows: {len(rows)}, passed: {len(trajectory)}, "
          f"didn't pass: {len(rejected)}")
    for r in rejected:
        print(f"  line {r['line_no']}: {r['status']}")
    print(f"Results saved in {out_path}")


if __name__ == "__main__":
    main(*sys.argv[1:])
