"""Source discovery: never run out of material, never repeat.

Two layers:
- a curated seed list of archive.org items known to carry Arabic/Egyptian film
  audio (checked for an mp4 derivative),
- live discovery through the archive.org advancedsearch API by Arabic title and
  mediatype, so the app finds items the seed list does not have.
"""
import json
import os
import random
import re
import urllib.parse
import urllib.request

UA = {"User-Agent": "SilentStudio/1.0 (personal sticker tool)"}
SEARCH = "https://archive.org/advancedsearch.php"
META = "https://archive.org/metadata/"
DL = "https://archive.org/download/"

ARABIC_QUERIES = [
    'mediatype:movies AND title:(فيلم)',
    'mediatype:movies AND title:(مسرحية)',
    'mediatype:movies AND subject:("Egyptian cinema")',
    'mediatype:movies AND subject:(Egypt) AND language:(Arabic)',
    'mediatype:movies AND title:(مصر)',
    'mediatype:movies AND title:(كوميدي)',
    'mediatype:movies AND title:(مسرح مصر)',
    'mediatype:movies AND title:(اسماعيل ياسين)',
    'mediatype:movies AND title:(عادل امام)',
    'mediatype:movies AND title:(احمد حلمي)',
]

SEED = [
    "el.-wesada.-el.khalya.-1080p.-watchi-t.-web-dl-normal-1406",
    "The_Night_of_Counting_the_Years",
]

VIDEO_EXT = (".mp4", ".m4v", ".mkv", ".avi", ".webm")


def _get(url, timeout=45):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def _has_arabic(s):
    return bool(re.search(r"[\u0600-\u06FF]", s or ""))


def search_identifiers(query, rows=40):
    params = {
        "q": query,
        "fl[]": ["identifier", "title", "language", "downloads"],
        "rows": str(rows),
        "page": "1",
        "output": "json",
        "sort[]": "downloads desc",
    }
    url = SEARCH + "?" + urllib.parse.urlencode(params, doseq=True)
    try:
        d = _get(url)
        return d.get("response", {}).get("docs", [])
    except Exception:
        return []


_CACHE_PATH = os.environ.get("ST_SOURCE_CACHE", os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "state", "source_cache.json"))
_cache = None


def _load_cache():
    global _cache
    if _cache is None:
        try:
            with open(_CACHE_PATH, encoding="utf-8") as f:
                _cache = json.load(f)
        except Exception:
            _cache = {}
    return _cache


def _save_cache():
    if _cache is None:
        return
    try:
        os.makedirs(os.path.dirname(_CACHE_PATH), exist_ok=True)
        with open(_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(_cache, f, ensure_ascii=False)
    except Exception:
        pass


def best_video(identifier, min_mb=40, max_mb=2500):
    """Return (filename, size_mb, duration_hint) for the most usable video file."""
    cache = _load_cache()
    if identifier in cache:
        return cache[identifier] or None
    try:
        d = _get(META + identifier)
    except Exception:
        return None
    meta = d.get("metadata", {})
    lang = (meta.get("language") or "").lower()
    title = meta.get("title") or ""
    if not (_has_arabic(title) or "arab" in lang or "egypt" in lang):
        # keep it, but only when the title looks Egyptian/Arabic at all
        if not (_has_arabic(title) or "arab" in lang):
            cache[identifier] = None
            _save_cache()
            return None
    best = None
    for f in d.get("files", []):
        name = f.get("name", "")
        if not name.lower().endswith(VIDEO_EXT):
            continue
        try:
            size_mb = int(f.get("size", 0)) / 1e6
        except Exception:
            continue
        if not (min_mb <= size_mb <= max_mb):
            continue
        score = 0
        if name.lower().endswith(".mp4"):
            score += 3
        if "512kb" in name.lower():
            score -= 2
        if f.get("format", "").lower() in ("h.264", "mpeg4"):
            score += 1
        if best is None or score > best[3]:
            best = (name, size_mb, f.get("length"), score)
    if not best:
        cache[identifier] = None
        _save_cache()
        return None
    out = {
        "identifier": identifier,
        "title": title,
        "file": best[0],
        "size_mb": round(best[1], 1),
        "url": DL + urllib.parse.quote(identifier) + "/" + urllib.parse.quote(best[0]),
    }
    cache[identifier] = out
    _save_cache()
    return out


def discover(used, limit=14):
    """Candidate sources not yet used. Seed list first, then live discovery."""
    out = []
    seen = set(used)
    for ident in SEED:
        if ident in seen:
            continue
        v = best_video(ident)
        if v:
            out.append(v)
            seen.add(ident)
    queries = ARABIC_QUERIES[:]
    random.shuffle(queries)
    for q in queries:
        if len(out) >= limit:
            break
        for doc in search_identifiers(q):
            ident = doc.get("identifier")
            if not ident or ident in seen:
                continue
            seen.add(ident)
            v = best_video(ident)
            if v:
                out.append(v)
            if len(out) >= limit:
                break
    return out


def _norm_title(s):
    return (s or '').replace('أ', 'ا').replace('إ', 'ا').replace('آ', 'ا') \
        .replace('ة', 'ه').replace('ى', 'ي').strip()


def discover_by_query(query, limit=6):
    """Sources for a named film / troupe / channel he asked for.

    The cache is checked first: a source we already found keeps its Arabic
    title, and archive.org's own search barely matches Arabic script.
    """
    out = []
    qn = _norm_title(query)
    for ident, meta in _load_cache().items():
        title = _norm_title(meta.get("title") if isinstance(meta, dict) else "")
        if qn and qn in title:
            v = best_video(ident)
            if v:
                out.append(v)
        if len(out) >= limit:
            return out
    if out:
        return out[:limit]
    q = 'mediatype:movies AND (title:(%s) OR subject:(%s))' % (query, query)
    BAD = ('لطمي', 'فتاوى', 'اناشيد', 'أناشيد', 'اطفال', 'أطفال', 'قران', 'قرآن')
    for doc in search_identifiers(q, rows=25):
        if any(b in (doc.get("title") or "") for b in BAD):
            continue
        ident = doc.get("identifier")
        if not ident:
            continue
        v = best_video(ident)
        if v:
            out.append(v)
        if len(out) >= limit:
            break
    return out
