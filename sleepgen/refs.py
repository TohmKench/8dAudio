"""Reference recordings for `sleepgen tune`: real sounds to measure generated ones against.

  python -m sleepgen refs fetch page_turns --query "page turn" -n 10
  python -m sleepgen refs check references/page_turns

`fetch` takes CC0 / public-domain recordings only, and writes `sources.json` next to them
with each one's author and link, so the provenance is kept even though CC0 asks for none.
Two sources:

  freesound  the biggest library of sound effects; downloads each one's high-quality preview.
             Needs a free API key (freesound.org/apiv2/apply) in FREESOUND_API_KEY, in a `.env`
             file, or via --key. The key is never written anywhere by this module.
  commons    Wikimedia Commons; needs no key, but has far fewer sound effects.

`--source auto` (the default) uses Freesound when there is a key, and Commons otherwise.

Your own recordings work too: drop them in the folder (any format ffmpeg reads).
"""

from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request

API = "https://freesound.org/apiv2/search/text/"
CC0 = "publicdomain/zero"  # Freesound's CC0 licence URL contains this
AGENT = "sleepgen-reference-fetch/1.0"


def api_key(explicit=None, env_file=".env"):
    if explicit:
        return explicit
    if os.environ.get("FREESOUND_API_KEY"):
        return os.environ["FREESOUND_API_KEY"]
    for path in (env_file, os.path.join(os.path.expanduser("~"), "sleepgen", ".env")):
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    k, _, v = line.strip().partition("=")
                    if k.strip() == "FREESOUND_API_KEY" and v.strip():
                        return v.strip().strip('"').strip("'")
    return None


class RateLimited(RuntimeError):
    """The site asked us to slow down and kept asking: stop and try again later."""


def _get(url, opener=None, sleep=None):
    """GET url. On HTTP 429 (too many requests), wait as asked (up to a minute) and try once
    more; if it is still 429, raise RateLimited."""
    import time
    import urllib.error
    sleep = sleep or time.sleep
    # Wikimedia asks automated clients to say who they are; SLEEPGEN_USER_AGENT can add a contact.
    req = urllib.request.Request(url, headers={"User-Agent": os.environ.get("SLEEPGEN_USER_AGENT") or AGENT})
    for attempt in range(2):
        try:
            with (opener or urllib.request.urlopen)(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            if attempt:
                raise RateLimited(f"{urllib.parse.urlparse(url).netloc} is rate limiting us") from e
            try:
                wait = float(e.headers.get("Retry-After", 10)) if e.headers else 10.0
            except ValueError:
                wait = 10.0
            sleep(min(max(wait, 1.0), 60.0))
    raise AssertionError("unreachable")


def _download_all(items, out_dir, query, opener, log, pause=0.0, sleep=None):
    """Download each item ({"id", "file", "download", and its credit fields}) into out_dir, one
    at a time, recording it in sources.json as soon as it is saved. A file that fails is skipped
    (nothing half-written is left); a site that keeps rate limiting stops the run politely."""
    import time
    sleep = sleep or time.sleep
    os.makedirs(out_dir, exist_ok=True)
    src_path = os.path.join(out_dir, "sources.json")
    sources = _load_sources(src_path)
    have = {s.get("id") for s in sources}
    first = True
    for r in items:
        if r["id"] in have:
            continue
        if not first and pause:
            sleep(pause)
        first = False
        try:
            data = _get(r["download"], opener, sleep)
        except RateLimited as e:
            log(f"  stopped: {e}; what was saved is kept, run the same command again later")
            break
        except OSError as e:  # urllib's errors are OSErrors: skip this one, carry on
            log(f"  skipped {r.get('name')!r}: {e}")
            continue
        if len(data) < 1024:
            log(f"  skipped {r.get('name')!r}: the download was empty")
            continue
        with open(os.path.join(out_dir, r["file"]), "wb") as fh:
            fh.write(data)
        entry = {k: v for k, v in r.items() if k != "download"}
        sources.append(dict(entry, query=query))
        have.add(r["id"])
        _save_sources(src_path, sources)
        log(f"  {r['file']}: {r.get('name')!r} by {r.get('author')} ({r.get('license')})")
    _save_sources(src_path, sources)
    return sources


def search(query, key, n=10, min_s=0.3, max_s=30.0, opener=None):
    """CC0 results for `query`, best rated first, at most n."""
    params = {
        "query": query,
        "filter": f'license:"Creative Commons 0" duration:[{min_s} TO {max_s}]',
        "fields": "id,name,username,license,url,previews,duration,avg_rating,num_downloads",
        "sort": "rating_desc",
        "page_size": str(min(150, max(n * 3, 15))),
        "token": key,
    }
    data = json.loads(_get(API + "?" + urllib.parse.urlencode(params), opener))
    out = []
    for r in data.get("results", []):
        if CC0 not in str(r.get("license", "")):  # belt and braces: CC0 only, whatever the filter did
            continue
        if not (r.get("previews") or {}).get("preview-hq-mp3"):
            continue
        out.append(r)
        if len(out) >= n:
            break
    return out


COMMONS_API = "https://commons.wikimedia.org/w/api.php"
# Commons' machine-readable licence codes for CC0 and public domain (extmetadata "License").
COMMONS_FREE = {"cc0", "pd", "public domain", "cc-zero", "cc0-1.0"}


def _plain(html):
    """Commons gives the author as HTML (often a link): just the words."""
    import re
    return " ".join(re.sub(r"<[^>]+>", " ", str(html or "")).split())


def search_commons(query, n=10, opener=None):
    """CC0 / public-domain audio files on Wikimedia Commons for `query`, at most n."""
    params = {
        "action": "query", "format": "json", "formatversion": "2",
        "generator": "search", "gsrsearch": f"{query} filetype:audio", "gsrnamespace": "6",
        "gsrlimit": str(min(50, max(n * 4, 20))),
        "prop": "imageinfo", "iiprop": "url|extmetadata|size|mime",
        "iiextmetadatafilter": "License|LicenseShortName|Artist",
    }
    data = json.loads(_get(COMMONS_API + "?" + urllib.parse.urlencode(params), opener))
    pages = sorted((data.get("query") or {}).get("pages", []), key=lambda p: p.get("index", 0))
    out = []
    for pg in pages:
        info = (pg.get("imageinfo") or [{}])[0]
        meta = info.get("extmetadata") or {}
        lic = str((meta.get("License") or {}).get("value", "")).strip().lower()
        short = str((meta.get("LicenseShortName") or {}).get("value", "")).strip().lower()
        if not (lic in COMMONS_FREE or short.startswith("cc0") or short.startswith("public domain")):
            continue
        if not str(info.get("mime", "")).startswith(("audio/", "application/ogg")) or not info.get("url"):
            continue
        if int(info.get("size") or 0) > 40_000_000:  # a long field recording, not a sound effect
            continue
        out.append({"id": f"commons:{pg.get('pageid')}", "name": pg.get("title", "").removeprefix("File:"),
                    "username": _plain((meta.get("Artist") or {}).get("value")) or "unknown",
                    "license": (meta.get("LicenseShortName") or {}).get("value", lic),
                    "url": info.get("descriptionurl"), "download": info["url"], "duration": None})
        if len(out) >= n:
            break
    return out


def fetch(query, out_dir, n=10, key=None, opener=None, log=print, source="auto", sleep=None):
    """Download up to n CC0 recordings for `query` into out_dir. Returns the sources list."""
    if source not in ("auto", "freesound", "commons"):
        raise ValueError("source must be auto, freesound or commons")
    key = api_key(key) if source != "commons" else None
    if source == "freesound" and not key:
        raise SystemExit("No Freesound API key: get a free one at https://freesound.org/apiv2/apply "
                         "and put FREESOUND_API_KEY=... in a .env file (or pass --key).")
    if source == "commons" or not key:
        if source == "auto":
            log("(no Freesound API key, so searching Wikimedia Commons instead)")
        return _fetch_commons(query, out_dir, n, opener, log, sleep)
    items = [{"file": f"freesound_{r['id']}.mp3", "id": r["id"], "name": r.get("name"), "author": r.get("username"),
              "url": r.get("url"), "license": r.get("license"), "duration": r.get("duration"),
              "source": "freesound", "download": r["previews"]["preview-hq-mp3"]}
             for r in search(query, key, n, opener=opener)]
    return _download_all(items, out_dir, query, opener, log, pause=0.5)


def _load_sources(path):
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _save_sources(path, sources):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(sources, fh, indent=1)


def _fetch_commons(query, out_dir, n, opener, log, sleep=None):
    try:
        found = search_commons(query, n, opener)
    except RateLimited as e:
        log(f"  stopped: {e}; run the same command again later")
        return _load_sources(os.path.join(out_dir, "sources.json"))
    items = []
    for r in found:
        ext = os.path.splitext(urllib.parse.urlparse(r["download"]).path)[1].lower()
        if ext not in (".ogg", ".oga", ".opus", ".wav", ".flac", ".mp3", ".webm"):
            continue
        items.append({"file": f"commons_{r['id'].split(':')[1]}{ext}", "id": r["id"], "name": r["name"],
                      "author": r["username"], "url": r["url"], "license": r["license"], "duration": None,
                      "source": "commons", "download": r["download"]})
    # Wikimedia's file servers throttle quick bursts: one file every few seconds.
    return _download_all(items, out_dir, query, opener, log, pause=3.0, sleep=sleep)


def check(folder, write_cuts=True, log=print):
    """Cut every recording in the folder into events and report them; with write_cuts, save
    each event as a WAV in <folder>/_cut so you can hear what the loop measures against."""
    import numpy as np

    from .eventmatch import Reference, write_wav
    ref = Reference.from_folder(folder)
    log(f"{len(ref.events)} events from {len({n.split('#')[0] for n in ref.names})} recordings; "
        f"room noise {ref.snr_db:.0f} dB under the events")
    if write_cuts:
        cut = os.path.join(folder, "_cut")
        os.makedirs(cut, exist_ok=True)
        for name, ev in zip(ref.names, ref.clips):
            safe = name.replace("#", "_").rsplit(".", 1)[0] + "_" + name.split("#")[1]
            y = ev / (np.max(np.abs(ev)) + 1e-9) * 0.5
            write_wav(os.path.join(cut, safe + ".wav"), np.stack([y, y], axis=1))
    for name, ev in zip(ref.names, ref.events):
        log(f"  {name}: {len(ev) / 48000:.2f} s")
    return ref
