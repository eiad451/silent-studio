"""The worker: one source in, one finished sticker out. No AI required."""
import json
import os
import random
import shutil
import tempfile
import time

from . import brain, pipeline as P, render, sources as S

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STATE_PATH = os.environ.get("ST_STATE", os.path.join(ROOT, "state", "state.json"))
OUT_DIR = os.environ.get("ST_OUT", os.path.join(ROOT, "stickers"))
ANALYSIS_LEN = 20.0


def load_state():
    try:
        with open(STATE_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"sources": {}, "texts": [], "stickers": []}


def save_state(st):
    os.makedirs(os.path.dirname(STATE_PATH), exist_ok=True)
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=1)
    os.replace(tmp, STATE_PATH)


def _frames(clip, times):
    out = []
    for t in times:
        fp = os.path.join(tempfile.mkdtemp(prefix="fr"), "f_%.1f.png" % t)
        P.run([P.FFMPEG, "-hide_banner", "-v", "error", "-y", "-ss", "%.2f" % t, "-i", clip,
               "-frames:v", "1", fp])
        if os.path.exists(fp):
            out.append(fp)
    return out


def analyse(clip, dur):
    wav = os.path.join(os.path.dirname(clip), "a.wav")
    P.to_wav(clip, wav)
    m_small = P.get_model(os.environ.get("ST_WHISPER_MODEL", "small"))
    w1, segs, info = P.transcribe(wav, model=m_small)
    m2 = P.get_model(os.environ.get("ST_WHISPER_MODEL2", "base"))
    w2, _, _ = P.transcribe(wav, model=m2, beam=1, temperature=0.2)
    laughs = P.laugh_profile(wav)
    cands = P.candidates(w1, laughs, dur, words_b=w2)
    return w1, segs, laughs, cands, wav


def pick(cands, clip, state, used_texts):
    """AI pick when it can, deterministic order otherwise."""
    fresh = [c for c in cands if P.norm(c["text"]) not in used_texts]
    if not fresh:
        return None
    top = fresh[:6]
    idx = brain.pick_window(top, frames_for=lambda c: _frames(
        clip, [c["start"] + 0.5, (c["start"] + c["end"]) / 2, c["end"] - 0.4]))
    if idx is not None:
        chosen = top[idx]
    else:
        chosen = top[0]
    # second opinion on the words before they go on screen
    ok = brain.faithful(chosen["text"], frames=_frames(clip, [chosen["start"] + 0.6]))
    if ok is False:
        for alt in top:
            if alt is chosen:
                continue
            if brain.faithful(alt["text"]) is not False:
                return alt
        return None
    return chosen


def cut_window(clip, cand, out):
    P.run([P.FFMPEG, "-hide_banner", "-v", "error", "-y", "-ss", "%.3f" % cand["start"],
           "-i", clip, "-t", "%.3f" % P.WIN,
           "-c:v", "libx264", "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "128k", "-ac", "1", "-ar", "44100",
           "-avoid_negative_ts", "make_zero", out])
    return out


def chunks_for(cand, offset=0.0):
    out = []
    for ch in cand["chunks"]:
        out.append({
            "text": ch["text"],
            "start": round(max(0.0, ch["start"] - offset), 3),
            "end": round(max(0.05, min(P.WIN, ch["end"] - offset)), 3),
        })
    return [c for c in out if c["end"] > c["start"]]


def refine(clip5, chosen, workdir):
    """Words only when three decodings agree on every content word.

    Timing comes from the fast model; wording from the big one. A window whose
    passes disagree is dropped, not patched: a garbled caption is worse than a
    missing sticker.
    """
    wav = os.path.join(workdir, "ref.wav")
    P.to_wav(clip5, wav)
    try:
        words, big_text, detail = P.three_way(wav)
    except Exception as e:
        print("three-way failed: %s" % e, flush=True)
        return None, None
    if not words:
        print("rejected: passes disagree | %r" % (detail,), flush=True)
        return None, None
    chunks = P.make_chunks(words, 0.0, P.WIN)
    if not chunks:
        return None, None
    for c in chunks:
        c["start"] = round(max(0.0, c["start"]), 3)
        c["end"] = round(min(P.WIN - 0.05, c["end"]), 3)
    kept = [c for c in chunks if c["end"] > c["start"] + 0.05]
    return (kept or None), big_text


def make_from_source(source, state, workdir=None, region=None, tag=""):
    """Produce one sticker from an archive.org style source dict."""
    workdir = workdir or tempfile.mkdtemp(prefix="st_")
    os.makedirs(workdir, exist_ok=True)
    dur = P.probe(source["url"])["duration"]
    if dur < 25:
        return None, "source too short"
    used_regions = [r for r in state.get("sources", {}).get(source["identifier"], {}).get("regions", [])]
    # Windows that begin and end on a speech boundary: a random slice makes its
    # first and last word ambiguous, which manufactures a one-word disagreement.
    best = None
    if os.environ.get("ST_VAD", "1") == "1":
        try:
            span = 120.0
            base = random.uniform(dur * 0.05, max(dur * 0.06, dur * 0.9 - span))
            probe = os.path.join(workdir, "probe.mp4")
            P.extract(source["url"], base, span, probe)
            pwav = os.path.join(workdir, "probe.wav")
            P.to_wav(probe, pwav)
            ws = P.speech_windows(pwav)
            print("vad windows: %d" % len(ws), flush=True)
        except Exception as e:
            print("vad failed: %s" % e, flush=True)
            ws = []
        for k, (a, b) in enumerate(ws):
            clip5 = os.path.join(workdir, "v%d.mp4" % k)
            try:
                P.extract(probe, a, b - a, clip5)
            except Exception as e:
                print("cut %d failed: %s" % (k, e), flush=True)
                continue
            marks = P.detect_logos(clip5)
            if marks:
                clip5 = P.remove_marks(clip5, marks, os.path.join(workdir, "v%dc.mp4" % k))
            chunks, verified = refine(clip5, {"text": ""}, workdir)
            if not chunks:
                print("window %d rejected" % k, flush=True)
                continue
            chosen = {"text": verified or "", "score": 0.0, "reasons": ["vad"]}
            best = (clip5, chosen, base + a, chunks, marks or [])
            print("window %d accepted: %s" % (k, chosen["text"]), flush=True)
            break

    # Fallback: several random slices per source.
    windows = int(os.environ.get("ST_WINDOWS", "6"))
    if best is None:
        for attempt in range(windows):
            if region is not None and attempt == 0:
                start = region
            else:
                lo, hi = dur * 0.08, dur * 0.92
                for _ in range(8):
                    start = random.uniform(lo, max(lo + 1, hi - ANALYSIS_LEN))
                    if all(abs(start - r) > 45 for r in used_regions):
                        break
            clip = os.path.join(workdir, "a%d.mp4" % attempt)
            try:
                P.extract(source["url"], start, ANALYSIS_LEN, clip)
            except Exception as e:
                return None, "extract failed: %s" % e
            w1, segs, laughs, cands, wav = analyse(clip, P.probe(clip)["duration"])
            if not cands:
                continue
            chosen = pick(cands, clip, state, set(state.get("texts", [])))
            if not chosen:
                continue
            clip5 = cut_window(clip, chosen, os.path.join(workdir, "clip5.mp4"))
            marks = P.detect_logos(clip5)
            if marks:
                clip5 = P.remove_marks(clip5, marks, os.path.join(workdir, "clip5_clean.mp4"))
            chunks, verified = refine(clip5, chosen, workdir)
            if not chunks:
                print("window %d rejected, trying the next" % attempt, flush=True)
                continue
            chosen["text"] = verified or chosen["text"]
            best = (clip5, chosen, start, chunks, marks or [])
            break
    if not best:
        return None, "every window failed the three-pass gate"

    clip5, chosen, start, chunks, marks = best
    out = os.path.join(workdir, "sticker.mp4")
    meas = P.build_sticker(clip5, chunks, out, workdir)
    ver = P.verify(out, chunks, workdir)
    if ver["failures"]:
        return None, "verify failed: %s" % ver["failures"]

    os.makedirs(OUT_DIR, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    slug = (tag or source["identifier"]).replace("/", "_")[:40]
    final = os.path.join(OUT_DIR, "%s-%s.mp4" % (stamp, slug))
    shutil.copyfile(out, final)
    frames = [os.path.basename(f) for f in ver["frames"]]
    return {
        "file": final,
        "name": os.path.basename(final),
        "text": chosen["text"],
        "chunks": chunks,
        "source": source.get("title") or source["identifier"],
        "identifier": source["identifier"],
        "start": round(start + chosen["start"], 2),
        "score": chosen["score"],
        "reasons": chosen["reasons"],
        "measurements": meas,
        "checks": {k: v for k, v in ver.items() if k != "frames"},
        "frames": frames,
        "marks_removed": marks,
        "made_at": stamp,
    }, None


def record(state, item, region_start=None):
    st = state
    src = st.setdefault("sources", {}).setdefault(item["identifier"], {"regions": []})
    src["regions"].append(round(item.get("start", 0), 1))
    src["regions"] = src["regions"][-40:]
    src["title"] = item.get("source")
    src["last_used"] = item["made_at"]
    st.setdefault("texts", []).append(P.norm(item["text"]))
    st["texts"] = st["texts"][-500:]
    st.setdefault("stickers", []).insert(0, {
        "name": item["name"], "text": item["text"], "source": item["source"],
        "made_at": item["made_at"], "measurements": item["measurements"],
        "checks": item["checks"],
    })
    st["stickers"] = st["stickers"][:200]
    save_state(st)


def make_batch(count=3, query=None, mood=None, log=print):
    """Autonomous batch: discover sources, keep going until `count` are made."""
    st = load_state()
    used = list(st.get("sources", {}).keys())
    pool = []
    if query:
        # What he named, or nothing. Never a random stand-in for a named film.
        pool = S.discover_by_query(query)
        if not pool:
            log("no source for: %s" % query)
            return [], ["مفيش مصدر بالاسم: %s" % query]
    else:
        pool = S.discover(used)
    made, errors = [], []
    tried = set()
    for source in pool:
        if len(made) >= count:
            break
        if source["identifier"] in tried:
            continue
        tried.add(source["identifier"])
        log("source: %s" % source.get("title"))
        item, err = make_from_source(source, st)
        if item:
            record(st, item)
            made.append(item)
            log("made: %s | %s" % (item["name"], item["text"]))
        else:
            errors.append("%s: %s" % (source["identifier"], err))
            log("skip: %s (%s)" % (source["identifier"], err))
    return made, errors


# ------------------------------------------------------------------- uploads

def style_upload(path, state=None, log=print):
    """His own video: cut the funniest beat, or style it whole when it is short."""
    st = state or load_state()
    workdir = tempfile.mkdtemp(prefix="up_")
    info = P.probe(path)
    dur = info["duration"]
    if dur <= 5.3:
        clip = P.extract(path, 0, min(dur, 5.0), os.path.join(workdir, "clip5.mp4"))
        w1, segs, laughs, cands, wav = analyse(clip, P.probe(clip)["duration"])
        text = " ".join(s["text"] for s in segs).strip()
        if text and len(P.norm(text)) > 3:
            chunks = P.make_chunks(w1, 0.0, min(dur, P.WIN))
            ok = brain.faithful(text)
            if ok is False:
                chunks = []
        else:
            chunks = []
        mode = "as_is"
        if not chunks:
            frames = _frames(clip, [0.6, dur / 2, max(0.8, dur - 0.6)])
            cap = brain.action_caption(frames)
            if cap:
                chunks = [{"text": cap, "start": 0.35, "end": min(1.55, max(1.6, dur - 0.2))}]
            else:
                chunks = []
        out = os.path.join(workdir, "sticker.mp4")
        meas = P.build_sticker(clip, chunks, out, workdir)
        ver = P.verify(out, chunks, workdir, mode=mode)
    else:
        # long video: search it for the funniest beat
        cands_all = []
        starts = []
        if dur <= 180:
            starts = [max(0.0, dur / 2 - ANALYSIS_LEN / 2)]
        else:
            starts = [dur * f for f in (0.15, 0.4, 0.65, 0.88)]
        best = None
        for s in starts:
            clip = os.path.join(workdir, "w%d.mp4" % int(s))
            P.extract(path, s, min(ANALYSIS_LEN, max(6.0, dur - s)), clip)
            w1, segs, laughs, cands, wav = analyse(clip, P.probe(clip)["duration"])
            for c in cands:
                c["_clip"] = clip
            cands_all.extend(cands[:4])
        if not cands_all:
            return None, "no speech found in that video"
        cands_all.sort(key=lambda c: c["score"], reverse=True)
        top = cands_all[:6]
        idx = brain.pick_window(top, frames_for=lambda c: _frames(
            c["_clip"], [c["start"] + 0.5, (c["start"] + c["end"]) / 2, c["end"] - 0.4]))
        chosen = top[idx] if idx is not None else top[0]
        clip5 = cut_window(chosen["_clip"], chosen, os.path.join(workdir, "clip5.mp4"))
        chunks, verified = refine(clip5, chosen, workdir)
        if not chunks:
            return None, "final pass disagreed with the window"
        out = os.path.join(workdir, "sticker.mp4")
        meas = P.build_sticker(clip5, chunks, out, workdir)
        ver = P.verify(out, chunks, workdir)
        text = verified or chosen["text"]
        mode = "cut"
    if ver["failures"]:
        return None, "verify failed: %s" % ver["failures"]
    os.makedirs(OUT_DIR, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    final = os.path.join(OUT_DIR, "%s-upload.mp4" % stamp)
    shutil.copyfile(out, final)
    return {
        "file": final, "name": os.path.basename(final),
        "text": text if 'text' in dir() else " ".join(c["text"] for c in chunks),
        "chunks": chunks, "source": "upload", "identifier": "upload",
        "start": 0.0, "score": 0.0, "reasons": [],
        "measurements": meas,
        "checks": {k: v for k, v in ver.items() if k != "frames"},
        "frames": [os.path.basename(f) for f in ver["frames"]],
        "made_at": stamp, "mode": mode,
    }, None
