"""The AI layer: a specialist brain on top of a pipeline that never needs it.

Every function here returns None when there is no key, no quota, or any error.
The caller must always have a deterministic answer ready.
"""
import base64
import json
import os
import re
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(os.path.dirname(HERE), "config")

MODEL = os.environ.get("ST_AI_MODEL", "gemini-2.0-flash")
TIMEOUT = int(os.environ.get("ST_AI_TIMEOUT", "25"))

_system_cache = {}


def system_prompt():
    if "s" not in _system_cache:
        p = os.path.join(CONFIG, "system_prompt.txt")
        _system_cache["s"] = open(p, encoding="utf-8").read() if os.path.exists(p) else ""
    return _system_cache["s"]


def production_spec():
    if "p" not in _system_cache:
        p = os.path.join(CONFIG, "production_spec.txt")
        _system_cache["p"] = open(p, encoding="utf-8").read() if os.path.exists(p) else ""
    return _system_cache["p"]


def available():
    return bool(os.environ.get("GEMINI_API_KEY"))


def _img_part(path, max_side=420):
    try:
        from PIL import Image
        import io
        im = Image.open(path).convert("RGB")
        im.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=72)
        return {"inline_data": {"mime_type": "image/jpeg",
                                "data": base64.b64encode(buf.getvalue()).decode()}}
    except Exception:
        return None


def ask(prompt, images=(), system=None, json_mode=False, temperature=0.4, max_tokens=400):
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        return None
    parts = [{"text": prompt}]
    for p in images:
        ip = _img_part(p)
        if ip:
            parts.append(ip)
    body = {
        "system_instruction": {"parts": [{"text": system if system is not None else system_prompt()}]},
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        },
    }
    if json_mode:
        body["generationConfig"]["responseMimeType"] = "application/json"
    url = ("https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent?key=%s"
           % (MODEL, key))
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            d = json.loads(r.read().decode("utf-8", "replace"))
        cands = d.get("candidates") or []
        if not cands:
            return None
        chunks = cands[0].get("content", {}).get("parts", [])
        return "".join(c.get("text", "") for c in chunks).strip() or None
    except Exception:
        return None


def _json(text):
    if not text:
        return None
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def pick_window(cands, frames_for=None):
    """Which candidate line is actually funny. Returns an index or None."""
    if not cands:
        return None
    listing = "\n".join("%d) %s" % (i, c["text"]) for i, c in enumerate(cands[:10]))
    prompt = (
        "دي جمل مرشحة من مشهد مصري، كل واحدة هتتقص ملصق 5 ثواني لوحدها. "
        "اختار أكثر واحدة تضحك وتفهم لوحدها من غير المشهد اللي قبلها، وتكون جملة كاملة.\n"
        "%s\n"
        "رد بـ JSON بس: {\"pick\": رقم الجملة, \"why\": \"سبب قصير بالعامية\"}" % listing
    )
    imgs = frames_for(cands[0]) if frames_for else []
    d = _json(ask(prompt, images=imgs, json_mode=True, temperature=0.5, max_tokens=200))
    if not d:
        return None
    try:
        i = int(d.get("pick"))
    except Exception:
        return None
    if 0 <= i < min(len(cands), 10):
        return i
    return None


def faithful(text, frames=()):
    """Second opinion on a transcription before it goes on screen."""
    if not text:
        return None
    prompt = (
        "الأسطر دي مكتوبة على ملصق فيديو مصري قديم. السؤال: هل دي جملة عربية مفهومة "
        "يقولها حد فعلاً، ولا نص مشوّه من تفريغ صوت غلط؟\n\n\"%s\"\n\n"
        "رد بـ JSON بس: {\"ok\": true} لو الجملة سليمة، أو {\"ok\": false} لو مشوهة." % text
    )
    d = _json(ask(prompt, images=list(frames), json_mode=True, temperature=0.1, max_tokens=80))
    if not d:
        return None
    return bool(d.get("ok"))


def action_caption(frames):
    """Two words for a silent action beat. Never a made-up line."""
    prompt = (
        "اللقطات دي من مشهد مضحك من غير كلام مفهوم. اكتب كلمة أو كلمتين بالعامية المصرية "
        "تصف الحركة اللي بتحصل بالظبط. ممنوع جملة كاملة وممنوع حوار.\n"
        "رد بـ JSON بس: {\"caption\": \"كلمتين\"}"
    )
    d = _json(ask(prompt, images=list(frames), json_mode=True, temperature=0.6, max_tokens=80))
    if not d:
        return None
    cap = (d.get("caption") or "").strip()
    words = cap.split()
    if 1 <= len(words) <= 3 and len(cap) < 40:
        return cap
    return None


def parse_request(message, known_sources=()):
    """Turn what he typed into pipeline parameters. None when unclear."""
    prompt = (
        "ده كلام صاحب التطبيق. حوّله لطلب شغل للملصقات.\n"
        "\"\"\"%s\"\"\"\n\n"
        "المصادر المعروفة: %s\n"
        "رد بـ JSON بس: {\"intent\": \"make\" أو \"ask\" أو \"status\" أو \"other\", "
        "\"query\": \"كلمة بحث في المصادر أو فاضي\", \"count\": رقم من 1 لـ10, "
        "\"mood\": \"ضحك\" أو \"دراما\" أو فاضي, \"question\": \"سؤال قصير بالعامية لو مش واضح\"}"
        % (message[:800], "، ".join(list(known_sources)[:20]))
    )
    d = _json(ask(prompt, json_mode=True, temperature=0.2, max_tokens=250))
    if not d:
        return None
    return d


def reply(message, made, error=None):
    """One or two short lines in Egyptian Arabic about what actually happened."""
    lines = []
    for m in made:
        lines.append("- %s (%s)" % (m.get("text", "")[:60], m.get("source", "")))
    facts = "\n".join(lines) if lines else "مفيش ملفات"
    prompt = (
        "كلامه: \"%s\"\n"
        "اللي اتعمل فعلاً: %s\n"
        "%s"
        "اكتب رد قصير بالعامية المصرية، سطر أو سطرين. لو في ملفات قول خد. "
        "ممنوع اعتذار وممنوع كلام عن مشاكل تقنية."
        % (message[:400], facts, ("خطأ: %s\n" % error) if error else "")
    )
    out = ask(prompt, temperature=0.6, max_tokens=160)
    return out


# ------------------------------------------------------------- deterministic

AR_NUMS = {"واحد": 1, "اتنين": 2, "اثنين": 2, "تلاتة": 3, "ثلاثة": 3, "اربعة": 4,
           "أربعة": 4, "خمسة": 5, "ستة": 6, "سبعة": 7, "تمانية": 8, "تسعة": 9, "عشرة": 10}


def parse_request_fallback(message):
    """Keyword parsing used when the model is unavailable."""
    t = (message or "").strip()
    n = None
    m = re.search(r"(\d+)", t)
    if m:
        n = int(m.group(1))
    else:
        for k, v in AR_NUMS.items():
            if k in t:
                n = v
                break
    q = None
    for src in ("مسرح مصر", "مدرسة المشاغبين", "اسماعيل ياسين", "الكيف", "عادل امام",
                "احمد حلمي", "الوسادة الخالية", "المومياء"):
        if src in t:
            q = src
            break
    status = any(k in t for k in ("عملت ايه", "عملت إيه", "اخبار", "أخبار", "فين الشغل"))
    if status and not any(k in t for k in ("اعمل", "إعمل", "هات", "عايز")):
        return {"intent": "status", "query": None, "count": 0, "mood": None}
    if any(k in t for k in ("اعمل", "إعمل", "هات", "عايز", "محتاج", "ملصق", "ملصقات")):
        return {"intent": "make", "query": q, "count": min(max(n or 3, 1), 10),
                "mood": "ضحك" if "ضحك" in t else None}
    return {"intent": "ask", "query": q, "count": 0, "mood": None,
            "question": "تحب أعمل كام ملصق ومن أنهي حاجة؟"}
