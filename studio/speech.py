"""The words, heard by the app instead of typed by him.

Two free routes, no card and no paid tier:

1. Gemini, when the app already has a free key in its environment. It hears
   Egyptian dialect far better than any model that fits on this box, and it
   answers in a second or two.
2. whisper.cpp large-v3-turbo q5 on the CPU: 573 MB, downloaded once, no key
   and no quota. Slower and rougher on dialect, so it is the fallback.

Nothing here is required for a sticker to be made: an empty string just leaves
the caption for him to write.
"""
import base64
import json
import os
import re
import tempfile
import urllib.request

from . import pipeline as P

SR = 16000
MAX_SECONDS = 15.0

GEMINI_MODEL = os.environ.get("ST_ASR_MODEL", os.environ.get("ST_AI_MODEL", "gemini-2.0-flash"))
GEMINI_TIMEOUT = int(os.environ.get("ST_ASR_TIMEOUT", "40"))

PROMPT = ("فرّغ الكلام اللي في التسجيل ده حرفيًا زي ما هو بالعامية المصرية. "
          "اكتب الجملة بس، من غير أي شرح أو تعليق أو علامات اقتباس. "
          "لو مفيش كلام مسموع، ارجع بسطر فاضي.")


def window_wav(src, start, dur, out, sr=SR):
    """The audio of the chosen window, 16 kHz mono, nothing else."""
    P.run([P.FFMPEG, "-hide_banner", "-v", "error", "-y",
           "-ss", "%.3f" % float(start), "-i", src, "-t", "%.3f" % float(dur),
           "-vn", "-ac", "1", "-ar", str(sr), "-f", "wav", out])
    return out


def clean(text):
    """One caption line: no cues, no brackets, no stray punctuation at the ends."""
    t = text or ""
    t = re.sub(r"\[[^\]]*\]|\([^)]*\)|\{[^}]*\}", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"^[\s\-–—،,.؟?!:؛«»\"']+", "", t)
    t = re.sub(r"[\s\-–—،,.:؛«»\"']+$", "", t)
    return t.strip()


def _gemini(wav):
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        return None
    with open(wav, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    body = {
        "contents": [{"role": "user", "parts": [
            {"inline_data": {"mime_type": "audio/wav", "data": data}},
            {"text": PROMPT},
        ]}],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 200},
    }
    url = ("https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent?key=%s"
           % (GEMINI_MODEL, key))
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=GEMINI_TIMEOUT) as r:
            d = json.loads(r.read().decode("utf-8", "replace"))
        parts = ((d.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
        return "".join(p.get("text", "") for p in parts).strip() or None
    except Exception:
        return None


_cpp = {}


def _local_model():
    from pywhispercpp.model import Model
    name = os.environ.get("ST_BIG_MODEL", "large-v3-turbo-q5_0")
    if name not in _cpp:
        threads = int(os.environ.get("ST_BIG_THREADS", "0")) or max(1, os.cpu_count() or 1)
        _cpp[name] = Model(name, redirect_whispercpp_logs_to=False, n_threads=threads)
    return _cpp[name]


def _local(wav):
    m = _local_model()
    kw = dict(language="ar", print_progress=False, print_realtime=False, temperature=0.0)
    try:
        segs = m.transcribe(wav, initial_prompt="كلام مصري عامي من مسرحية أو فيلم", **kw)
    except TypeError:
        segs = m.transcribe(wav, **kw)
    return " ".join((s.text or "").strip() for s in segs).strip()


def listen(src, start, end, log=print):
    """The words spoken in src between start and end. '' when it hears none."""
    dur = max(0.5, min(MAX_SECONDS, float(end) - float(start)))
    tmp = tempfile.mkdtemp(prefix="lis_")
    wav = os.path.join(tmp, "a.wav")
    window_wav(src, start, dur, wav)
    if not os.path.exists(wav) or os.path.getsize(wav) < 2000:
        return ""
    text = None
    try:
        text = _gemini(wav)
    except Exception as e:
        log("gemini: %s" % e)
    if not text:
        try:
            text = _local(wav)
        except Exception as e:
            log("whisper: %s" % e)
            raise
    return clean(text)
