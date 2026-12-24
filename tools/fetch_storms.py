"""Build the storm files for the dashboard from GOES proton measurements.

    python tools/fetch_storms.py

Downloads three monthly files from NOAA NCEI and the NOAA list of solar proton
events, checks them against known values and writes dashboard/public/data.
Nothing is written unless every check passes. Needs only the standard library.

If Python on macOS reports CERTIFICATE_VERIFY_FAILED, run it with
SSL_CERT_FILE=/etc/ssl/cert.pem in front.
"""
import csv
import hashlib
import html
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

ARCHIVE = "https://www.ncei.noaa.gov/data/goes-space-environment-monitor/access/avg/"
EVENT_LIST = "https://umbra.nascom.nasa.gov/SEP/"
OUTPUT = Path(__file__).resolve().parents[1] / "dashboard" / "public" / "data"

STEP = timedelta(minutes=5)
SAMPLES = 4 * 24 * 12  # four days
ALERT_PFU = 10

# "expected" holds control values worked out from the same files beforehand.
STORMS = [
    {
        "id": "2000", "title": "July 2000", "spacecraft": "GOES-8",
        "path": "2000/07/goes08/csv/g08_eps_5m_20000701_20000731.csv",
        "columns": {"p10": "p3_flux_ic", "p100": "p7_flux_ic"},
        "start": datetime(2000, 7, 14, 6), "listed": "Jul 14/1045",
        "expected": {
            "onset": "2000-07-14T10:45Z",
            "peak10": ("2000-07-15T12:30Z", 24000), "peak100": ("2000-07-14T16:20Z", 408),
        },
    },
    {
        "id": "2003", "title": "October 2003", "spacecraft": "GOES-11",
        "path": "2003/10/goes11/csv/g11_eps_5m_20031001_20031031.csv",
        "columns": {"p10": "p3_flux_ic", "p100": "p7_flux_ic"},
        "start": datetime(2003, 10, 28), "listed": "Oct 28/1215",
        "expected": {
            "onset": "2003-10-28T12:15Z",
            "peak10": ("2003-10-29T06:15Z", 29500), "peak100": ("2003-10-29T00:15Z", 186),
        },
    },
    {
        "id": "2017", "title": "September 2017", "spacecraft": "GOES-15",
        "path": "2017/09/goes15/csv/g15_epead_cpflux_5m_20170901_20170930.csv",
        "columns": {"p10": "ZPGT10W", "p100": "ZPGT100W"},
        "start": datetime(2017, 9, 10, 12), "listed": "Sep 10/1645",
        "expected": {
            "onset": "2017-09-10T16:35Z",
            "peak10": ("2017-09-11T11:40Z", 1333), "peak100": ("2017-09-10T22:20Z", 61.5),
        },
    },
]


def download(url):
    request = urllib.request.Request(url, headers={"User-Agent": "helios-dashboard"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def stamp(time):
    return time.strftime("%Y-%m-%dT%H:%MZ")


def read_window(raw, storm):
    """Four days of 5-minute samples. Negative values mark missing data and become None."""
    lines = raw.decode("ascii").splitlines()
    header = [line.strip() for line in lines].index("data:") + 1
    rows = {}
    for row in csv.DictReader(lines[header:]):
        time = datetime.strptime(row["time_tag"].strip(), "%Y-%m-%d %H:%M:%S.%f")
        rows[time] = {key: float(row[name]) for key, name in storm["columns"].items()}
    times = [storm["start"] + STEP * i for i in range(SAMPLES)]
    absent = [stamp(time) for time in times if time not in rows]
    if absent:
        raise ValueError(f"{storm['id']}: {len(absent)} samples are not in the file, first {absent[0]}")
    return times, {
        key: [value if value >= 0 else None for value in (rows[time][key] for time in times)]
        for key in storm["columns"]
    }


def summarise(times, flux):
    def peak(values):
        value, index = max((v, -i) for i, v in enumerate(values) if v is not None)
        return stamp(times[-index]), value

    above = [value is not None and value >= ALERT_PFU for value in flux["p10"]]
    first = next(i for i in range(len(above) - 2) if all(above[i:i + 3]))
    return {"onset": stamp(times[first]), "peak10": peak(flux["p10"]), "peak100": peak(flux["p100"])}


def check(storm, found):
    """Times must match exactly, fluxes to three significant figures."""
    wrong = []
    for key, expected in storm["expected"].items():
        if key == "onset":
            matches = found[key] == expected
        else:
            matches = found[key][0] == expected[0] and float(f"{found[key][1]:.3g}") == float(f"{expected[1]:.3g}")
        if not matches:
            wrong.append(f"{storm['id']} {key}: expected {expected}, found {found[key]}")
    if wrong:
        raise ValueError("Control values do not match:\n" + "\n".join(wrong))


def read_event(page, storm):
    """Start, peak and flare position of one event in the NOAA list."""
    text = html.unescape(re.sub(r"<[^>]*>", "", page.decode("latin-1")))
    year = storm["id"]
    section = re.search(rf"\n\s*{year}\s*\n(.*?)(?=\n\s*{int(year) + 1}\s*\n|\Z)", text, re.S)
    if not section or section[1].count(storm["listed"]) != 1:
        raise ValueError(f"{year}: event {storm['listed']} not found once in {EVENT_LIST}")
    entry = section[1][section[1].index(storm["listed"]):]
    number = r"(\w{3})\s(\d\d)/(\d{4})"
    head = re.match(rf"{number}\s*{number}\s*([\d,]+)", entry)
    place = re.search(r"([NS])(\d\d)/?([EW])(\d\d)", entry)
    if not head or not place:
        raise ValueError(f"{year}: cannot read the entry {entry[:120]!r}")

    def time(month, day, clock):
        return stamp(datetime.strptime(f"{year} {month} {day} {clock}", "%Y %b %d %H%M"))

    return {
        "onset": time(*head.group(1, 2, 3)),
        "peak": time(*head.group(4, 5, 6)),
        "peakPfu": int(head[7].replace(",", "")),
        "flare": {
            "label": "".join(place.groups()),
            "latitude": int(place[2]) * (1 if place[1] == "N" else -1),
            "west": int(place[4]) * (1 if place[3] == "W" else -1),
        },
    }


def main():
    with ThreadPoolExecutor(4) as pool:
        page = pool.submit(download, EVENT_LIST)
        files = [pool.submit(download, ARCHIVE + storm["path"]) for storm in STORMS]
        page, files = page.result(), [file.result() for file in files]
    retrieved = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")

    documents = {}
    for storm, raw in zip(STORMS, files):
        times, flux = read_window(raw, storm)
        found = summarise(times, flux)
        check(storm, found)
        listed = read_event(page, storm)
        documents[storm["id"]] = {
            "id": storm["id"],
            "title": storm["title"],
            "spacecraft": storm["spacecraft"],
            "source": {
                "url": ARCHIVE + storm["path"],
                "retrieved": retrieved,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "columns": storm["columns"],
            },
            "start": stamp(storm["start"]),
            "stepMinutes": 5,
            "onset": found["onset"],
            "peak10": dict(zip(("time", "pfu"), found["peak10"])),
            "peak100": dict(zip(("time", "pfu"), found["peak100"])),
            "noaa": {"url": EVENT_LIST, "retrieved": retrieved, **listed},
            **flux,
        }
        print(f"{storm['title']}: control values match")
        print(f"  start  measured {found['onset']}  NOAA list {listed['onset']}")
        print(f"  peak   measured {found['peak10'][0]} {found['peak10'][1]:,.0f} pfu  "
              f"NOAA list {listed['peak']} {listed['peakPfu']:,} pfu")
        print(f"  flare  {listed['flare']['label']}  missing samples "
              f"{sum(v is None for v in flux['p10'])} and {sum(v is None for v in flux['p100'])}")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, document in documents.items():
        (OUTPUT / f"storm-{name}.json").write_text(json.dumps(document, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
