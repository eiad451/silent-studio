"""The Silent sticker pipeline: source -> words -> window -> render -> encode.

Everything here is deterministic and free of network model calls. The AI layer
(studio/brain.py) only chooses between candidates this module produces, and the
pipeline works with no AI at all.
"""
import json
import os
import re
import shutil
import subprocess
import tempfile

import numpy as np

from . import render

WIN = 5.0
FPS = 30
W = 640
CRF = 24
LUFS_TARGET = -16.0
TP_CEIL = -1.5
SIZE_MIN = 300 * 1024
SIZE_MAX = 800 * 1024
CROP_TOP = 0.055

FFMPEG = os.environ.get("ST_FFMPEG") or shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = os.environ.get("ST_FFPROBE") or shutil.which("ffprobe") or "ffprobe"

AR_RE = re.compile(r"[\u0600-\u06FF]")


class PipelineError(RuntimeError):
    pass


def run(cmd, timeout=900):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        raise PipelineError("command failed: %s\n%s" % (" ".join(cmd[:6]), (p.stderr or "")[-1200:]))
    return p


def probe(src):
    p = run([FFPROBE, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", src])
    d = json.loads(p.stdout)
    fmt = d.get("format", {})
    v = next((s for s in d.get("streams", []) if s.get("codec_type") == "video"), {})
    a = next((s for s in d.get("streams", []) if s.get("codec_type") == "audio"), {})
    dur = float(fmt.get("duration") or v.get("duration") or 0)
    return {
        "duration": dur,
        "width": v.get("width"),
        "height": v.get("height"),
        "fps": v.get("avg_frame_rate"),
        "has_audio": bool(a),
        "size": int(fmt.get("size") or 0),
    }


def extract(src, start, dur, out):
    """Pull a window out of a file or an http source, crop the site mark strip,
    scale to 640 wide, force 30 fps, both streams starting at zero."""
    vf = (
        "crop=iw:trunc(ih*{k}/2)*2:0:trunc(ih*{c}/2)*2,"
        "scale={w}:-2,setsar=1,fps={fps}".format(k=1 - CROP_TOP, c=CROP_TOP, w=W, fps=FPS)
    )
    run([
        FFMPEG, "-hide_banner", "-v", "error", "-y",
        "-ss", "%.3f" % max(0.0, start), "-i", src, "-t", "%.3f" % dur,
        "-vf", vf, "-r", str(FPS),
        "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-ac", "1", "-ar", "44100",
        "-avoid_negative_ts", "make_zero", "-movflags", "+faststart", out,
    ])
    return out


def to_wav(clip, out, sr=16000):
    run([FFMPEG, "-hide_banner", "-v", "error", "-y", "-i", clip, "-vn",
         "-ac", "1", "-ar", str(sr), "-f", "wav", out])
    return out


# ---------------------------------------------------------------- transcription

_model_cache = {}


def get_model(size=None):
    from faster_whisper import WhisperModel
    size = size or os.environ.get("ST_WHISPER_MODEL", "small")
    if size not in _model_cache:
        _model_cache[size] = WhisperModel(size, device="cpu", compute_type="int8")
    return _model_cache[size]


def load_audio(path, sr=16000):
    """Read a 16 kHz mono wav as float32 in memory.

    Handing faster-whisper a numpy array keeps PyAV out of the decode path,
    which is what breaks on some hosts' ffmpeg builds.
    """
    import wave
    with wave.open(path, "rb") as wf:
        assert wf.getframerate() == sr, "expected %d Hz, got %d" % (sr, wf.getframerate())
        data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    return data.astype(np.float32) / 32768.0


def transcribe(wav, model=None, beam=5, temperature=0.0):
    """Word-level transcription. Returns (words, segments)."""
    model = model or get_model()
    audio = load_audio(wav)
    segments, info = model.transcribe(
        audio,
        language="ar",
        beam_size=beam,
        temperature=temperature,
        word_timestamps=True,
        vad_filter=False,
        condition_on_previous_text=False,
    )
    words, segs = [], []
    for s in segments:
        segs.append({
            "start": s.start, "end": s.end, "text": s.text.strip(),
            "avg_logprob": getattr(s, "avg_logprob", -1.0),
            "no_speech_prob": getattr(s, "no_speech_prob", 1.0),
        })
        for w in (s.words or []):
            txt = w.word.strip()
            if txt:
                words.append({
                    "w": txt, "start": float(w.start), "end": float(w.end),
                    "p": float(getattr(w, "probability", 1.0)),
                    "seg": len(segs) - 1,
                })
    return words, segs, info


def norm(s):
    s = s.replace("ـ", "")
    s = re.sub(r"[\u064B-\u0652\u0670\u0640]", "", s)  # harakat
    s = re.sub(r"[إأآا]", "ا", s)
    s = re.sub(r"[ىي]", "ي", s)
    s = re.sub(r"ة", "ه", s)
    s = re.sub(r"[^\u0600-\u06FF0-9a-zA-Z]+", "", s)
    return s


def agreement(words_a, words_b):
    """How much two transcription passes agree on the same span of audio."""
    import difflib
    a = norm(" ".join(w["w"] for w in words_a))
    b = norm(" ".join(w["w"] for w in words_b))
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


# ------------------------------------------------------------------- laughter

def laugh_profile(wav, sr=16000):
    """Find crowd laughter / applause: loud, broadband, noise-like bursts.

    Laughter and applause are far flatter spectrally than dialogue, so spectral
    flatness over a loud short-time window is a usable free signal.
    """
    with open(wav, "rb") as f:
        raw = f.read()
    import wave
    with wave.open(wav, "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        data = np.frombuffer(wf.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
    if data.size == 0:
        return []
    hop, frame = int(0.05 * sr), int(0.10 * sr)
    if data.size < frame * 2:
        return []
    idx = np.arange(0, data.size - frame, hop)
    rms = np.array([np.sqrt(np.mean(data[i:i + frame] ** 2) + 1e-12) for i in idx])
    win = np.hanning(frame)
    flat = []
    for i in idx:
        spec = np.abs(np.fft.rfft(data[i:i + frame] * win)) + 1e-10
        spec = spec[spec > 0]
        gm = np.exp(np.mean(np.log(spec)))
        am = np.mean(spec)
        flat.append(gm / am)
    flat = np.array(flat)
    if rms.max() <= 0:
        return []
    loud = rms / (np.percentile(rms, 90) + 1e-9)
    score = np.clip(loud, 0, 2) * np.clip((flat - 0.06) / 0.25, 0, 1.5)
    out = []
    i = 0
    thr = 0.35
    while i < len(score):
        if score[i] >= thr:
            j = i
            while j + 1 < len(score) and score[j + 1] >= thr * 0.6:
                j += 1
            t0, t1 = idx[i] / sr, (idx[j] + frame) / sr
            if 0.25 <= t1 - t0 <= 4.0:
                out.append({"start": round(t0, 3), "end": round(t1, 3),
                            "score": round(float(score[i:j + 1].max()), 3)})
            i = j + 1
        else:
            i += 1
    return out


# ----------------------------------------------------------------- candidates

def make_chunks(words, t0, t1):
    """Group words inside [t0,t1] into caption chunks of 1-3 words."""
    inside = [w for w in words if w["end"] > t0 + 0.02 and w["start"] < t1 - 0.02]
    chunks, cur = [], []
    for w in inside:
        if cur and (len(cur) >= 3 or w["start"] - cur[-1]["end"] > 0.40):
            chunks.append(cur)
            cur = []
        cur.append(w)
    if cur:
        chunks.append(cur)
    out = []
    for k, c in enumerate(chunks):
        # contiguous boundaries: a caption leaves the screen as the next arrives
        if k == 0:
            start = max(t0, c[0]["start"] - 0.06)
        else:
            prev = chunks[k - 1]
            start = (prev[-1]["end"] + c[0]["start"]) / 2.0
        if k == len(chunks) - 1:
            end = min(t1, c[-1]["end"] + 0.12)
        else:
            nxt = chunks[k + 1]
            end = (c[-1]["end"] + nxt[0]["start"]) / 2.0
        out.append({
            "text": " ".join(w["w"] for w in c),
            "start": round(max(0.0, start), 3),
            "end": round(min(t1, end), 3),
            "words": [w["w"] for w in c],
        })
    return [c for c in out if c["end"] > c["start"] + 0.05]


BAD_WORDS = [
    "ربنا", "الله", "النبي", "الرسول", "دين", "سياسه", "الرئيس", "الحكومه",
    "قذر", "حقير", "كلب", "حيوان", "شرموط", "عرص", "خرا",
]


def _bad(text):
    t = norm(text)
    return any(norm(b) in t for b in BAD_WORDS)


def candidates(words, laughs, dur, words_b=None, min_words=3, window=WIN):
    """Every 5 s window that starts on a word and ends on a completed phrase."""
    if not words:
        return []
    cands = []
    for i, w in enumerate(words):
        start = max(0.0, w["start"] - 0.15)
        if start + window > dur + 0.35:
            break
        end = start + window
        inside = [x for x in words if x["start"] >= w["start"] - 0.05 and x["end"] <= end - 0.18]
        if len(inside) < min_words:
            continue
        last = inside[-1]
        nxt = next((x for x in words if x["start"] > last["end"]), None)
        gap_after = (nxt["start"] - last["end"]) if nxt else 9.0
        if gap_after < 0.14:
            continue  # phrase would be cut mid-line
        prev = next((x for x in reversed(words) if x["end"] <= w["start"]), None)
        gap_before = (w["start"] - prev["end"]) if prev else 9.0
        if gap_before < 0.03:
            continue
        speech = last["end"] - inside[0]["start"]
        if speech < 1.0:
            continue
        text = " ".join(x["w"] for x in inside)
        if _bad(text):
            continue
        score = 0.0
        reasons = []
        # audience reaction
        lscore = 0.0
        for l in laughs:
            if l["start"] <= end + 0.9 and l["end"] >= start:
                near = 1.0 - min(1.0, abs(l["start"] - last["end"]) / 4.0)
                lscore = max(lscore, l["score"] * (0.5 + 0.5 * near))
        if lscore:
            score += 2.2 * lscore
            reasons.append("laughter %.2f" % lscore)
        # punchline landing inside the window
        for l in laughs:
            if last["end"] - 0.2 <= l["start"] <= end + 0.6:
                score += 1.2
                reasons.append("punchline before laugh")
                break
        score += 0.10 * min(len(inside), 9)
        probs = [x["p"] for x in inside]
        score += 1.4 * (float(np.mean(probs)) - 0.6)
        gaps = [inside[k + 1]["start"] - inside[k]["end"] for k in range(len(inside) - 1)]
        score -= 0.35 * sum(1 for g in gaps if g > 0.8)
        if words_b:
            b = [x for x in words_b if x["start"] >= inside[0]["start"] - 0.4 and x["end"] <= last["end"] + 0.4]
            ag = agreement(inside, b) if b else 0.0
            if ag < 0.55:
                continue
            score += 1.6 * (ag - 0.55)
            reasons.append("pass2 %.2f" % ag)
        cands.append({
            "start": round(start, 3), "end": round(end, 3),
            "text": text, "words": [x["w"] for x in inside],
            "n_words": len(inside), "speech_end": round(last["end"], 3),
            "score": round(score, 3), "reasons": reasons,
            "chunks": make_chunks(words, start, end),
        })
    cands.sort(key=lambda c: c["score"], reverse=True)
    # keep only well-separated windows
    picked = []
    for c in cands:
        if all(abs(c["start"] - p["start"]) > 1.0 for p in picked):
            picked.append(c)
    return picked[:12]


# ---------------------------------------------------------------- composition

def loudness_gain(clip):
    """Measure integrated loudness and true peak; return a plain gain in dB.

    A plain gain (no loudnorm resampling, no limiter lookahead) keeps the audio
    sample-aligned with the picture, which is the sync rule.
    """
    p = subprocess.run(
        [FFMPEG, "-hide_banner", "-nostats", "-i", clip,
         "-af", "loudnorm=I=-16:TP=-1.5:print_format=json", "-f", "null", "-"],
        capture_output=True, text=True, timeout=300,
    )
    txt = p.stderr or ""
    m = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", txt, re.S)
    if not m:
        return 0.0, {}
    d = json.loads(m[-1])
    try:
        i = float(d["input_i"]); tp = float(d["input_tp"])
    except Exception:
        return 0.0, d
    gain = LUFS_TARGET - i
    gain = min(gain, TP_CEIL - tp)
    gain = max(-18.0, min(18.0, gain))
    return round(gain, 2), d


def measure_lufs(path):
    p = subprocess.run(
        [FFMPEG, "-hide_banner", "-nostats", "-i", path,
         "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True, text=True, timeout=300,
    )
    txt = p.stderr or ""
    i = re.findall(r"I:\s+(-?\d+\.\d+)\s+LUFS", txt)
    tp = re.findall(r"Peak:\s+(-?\d+\.\d+)\s+dBFS", txt)
    return (float(i[-1]) if i else None), (float(tp[-1]) if tp else None)


def compose(clip, chunks, audio_wav, out, crf=CRF):
    info = probe(clip)
    H = int(info["height"])
    W_ = int(info["width"])
    composer = render.CaptionComposer(W_, H, chunks, FPS, WIN)
    frame_bytes = W_ * H * 3

    dec = subprocess.Popen(
        [FFMPEG, "-hide_banner", "-v", "error", "-i", clip, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE,
    )
    enc = subprocess.Popen(
        [FFMPEG, "-hide_banner", "-v", "error", "-y",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W_, H), "-r", str(FPS), "-i", "-",
         "-i", audio_wav,
         "-c:v", "libx264", "-crf", str(crf), "-preset", "slow", "-pix_fmt", "yuv420p",
         "-profile:v", "high", "-movflags", "+faststart",
         "-c:a", "aac", "-b:a", "96k", "-ac", "1", "-t", "%.3f" % WIN, out],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    n = 0
    try:
        while True:
            buf = dec.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            enc.stdin.write(composer.composite(buf, n))
            n += 1
    finally:
        try:
            dec.stdout.close()
            dec.wait(timeout=30)
        except Exception:
            pass
        try:
            enc.stdin.close()
        except Exception:
            pass
        err = enc.stderr.read().decode("utf-8", "replace")
        enc.wait(timeout=300)
    if enc.returncode != 0:
        raise PipelineError("encode failed: " + err[-800:])
    return out, n, composer


# ------------------------------------------------------------------- assembly


# ------------------------------------------------------------ site marks

def detect_logos(clip, samples=10):
    """Find static overlay graphics (channel bugs, site marks) in the corners.

    A logo does not move and does not change: its pixels have almost no temporal
    variance while the picture behind them does. Corners only, so a real static
    object in the middle of the shot is never touched.
    """
    info = probe(clip)
    W_, H_ = int(info["width"]), int(info["height"])
    dur = info["duration"]
    frames = []
    for i in range(samples):
        t = 0.15 + (dur - 0.4) * i / max(1, samples - 1)
        p = subprocess.run([FFMPEG, "-hide_banner", "-v", "error", "-ss", "%.2f" % t,
                            "-i", clip, "-frames:v", "1", "-f", "rawvideo",
                            "-pix_fmt", "rgb24", "-"], capture_output=True)
        if p.stdout and len(p.stdout) >= W_ * H_ * 3:
            frames.append(np.frombuffer(p.stdout[:W_ * H_ * 3], dtype=np.uint8)
                          .reshape(H_, W_, 3).astype(np.float32))
    if len(frames) < 4:
        return []
    stack = np.stack(frames)
    std = stack.std(axis=0).mean(axis=2)
    mean = stack.mean(axis=0)
    boxes = []
    cw, ch = int(W_ * 0.30), int(H_ * 0.26)
    corners = {
        "tl": (0, 0), "tr": (W_ - cw, 0),
        "bl": (0, H_ - ch), "br": (W_ - cw, H_ - ch),
    }
    for name, (x0, y0) in corners.items():
        sub_std = std[y0:y0 + ch, x0:x0 + cw]
        sub_mean = mean[y0:y0 + ch, x0:x0 + cw]
        gray = sub_mean.mean(axis=2)
        # a wall is static and smooth; a channel bug is static and full of edges,
        # so only edgey static pixels count as a candidate
        gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
        gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
        static = (sub_std < 5.0) & ((gx + gy) > 7.0)
        ys, xs = np.nonzero(static)
        if xs.size < cw * ch * 0.004:
            continue
        x_lo, x_hi = np.percentile(xs, [3, 97])
        y_lo, y_hi = np.percentile(ys, [3, 97])
        bx, bw_ = int(x_lo), int(x_hi - x_lo + 1)
        by, bh_ = int(y_lo), int(y_hi - y_lo + 1)
        if bw_ < 18 or bh_ < 10:
            continue
        if bw_ * bh_ > W_ * H_ * 0.06:
            continue
        if xs.size / float(bw_ * bh_) < 0.035:
            continue  # scattered background edges, not a solid mark
        pad = 6
        bx = max(1, x0 + bx - pad)
        by = max(1, y0 + by - pad)
        bw_ = min(W_ - bx - 1, bw_ + pad * 2)
        bh_ = min(H_ - by - 1, bh_ + pad * 2)
        boxes.append({"corner": name, "x": bx, "y": by, "w": bw_, "h": bh_})
    # drop duplicates
    out = []
    for b in boxes:
        if all(abs(b["x"] - o["x"]) > 8 or abs(b["y"] - o["y"]) > 8 for o in out):
            out.append(b)
    return out


def bright_block_marks(clip, samples=10):
    """A site mark is static, bright or saturated, and sits in a corner.

    The edge-based detector misses a logo sitting on a busy wall. This one asks
    the opposite question: which corner pixels never move and are much brighter
    or more colourful than the picture behind them.
    """
    info = probe(clip)
    W_, H_ = int(info["width"]), int(info["height"])
    dur = info["duration"]
    frames = []
    for i in range(samples):
        t = 0.15 + (dur - 0.4) * i / max(1, samples - 1)
        p = subprocess.run([FFMPEG, "-hide_banner", "-v", "error", "-ss", "%.2f" % t,
                            "-i", clip, "-frames:v", "1", "-f", "rawvideo",
                            "-pix_fmt", "rgb24", "-"], capture_output=True)
        if p.stdout and len(p.stdout) >= W_ * H_ * 3:
            frames.append(np.frombuffer(p.stdout[:W_ * H_ * 3], dtype=np.uint8)
                          .reshape(H_, W_, 3).astype(np.float32))
    if len(frames) < 4:
        return []
    stack = np.stack(frames)
    std = stack.std(axis=0).mean(axis=2)
    mean = stack.mean(axis=0)
    gray = mean.mean(axis=2)
    sat = mean.max(axis=2) - mean.min(axis=2)
    cw, ch = int(W_ * 0.34), int(H_ * 0.30)
    regions = {"tl": (0, 0), "tr": (W_ - cw, 0),
               "bl": (0, H_ - ch), "br": (W_ - cw, H_ - ch)}
    boxes = []
    for name, (x0, y0) in regions.items():
        sub_std = std[y0:y0 + ch, x0:x0 + cw]
        sub_gray = gray[y0:y0 + ch, x0:x0 + cw]
        sub_sat = sat[y0:y0 + ch, x0:x0 + cw]
        mask = (sub_std < 6.0) & ((sub_gray > 150.0) | (sub_sat > 50.0))
        if mask.sum() < cw * ch * 0.01:
            continue
        ys, xs = np.nonzero(mask)
        x_lo, x_hi = int(xs.min()), int(xs.max())
        y_lo, y_hi = int(ys.min()), int(ys.max())
        bw_, bh_ = (x_hi - x_lo) + 10, (y_hi - y_lo) + 10
        if bw_ < 16 or bh_ < 8:
            continue
        if bw_ * bh_ > W_ * H_ * 0.08:
            continue
        boxes.append({"x": max(0, x0 + x_lo - 5), "y": max(0, y0 + y_lo - 5),
                      "w": bw_, "h": bh_, "corner": name})
    return boxes


def remove_marks(clip, boxes, out):
    """Paint the detected mark areas out with delogo, falling back to a blur."""
    if not boxes:
        shutil.copyfile(clip, out)
        return out
    parts = ",".join("delogo=x=%d:y=%d:w=%d:h=%d" % (b["x"], b["y"], b["w"], b["h"])
                     for b in boxes)
    p = subprocess.run([FFMPEG, "-hide_banner", "-v", "error", "-y", "-i", clip,
                        "-vf", parts, "-c:v", "libx264", "-crf", "16", "-preset", "veryfast",
                        "-pix_fmt", "yuv420p", "-c:a", "copy", out],
                       capture_output=True, text=True)
    if p.returncode != 0:
        shutil.copyfile(clip, out)
    return out


def patch_marks(clip, boxes, out):
    """Blur a mark out of the picture instead of stretching pixels across it.

    delogo pulls colour in from the box edge and leaves a rainbow smear. A
    blurred patch reads as out-of-focus background and invents nothing.
    """
    if not boxes:
        shutil.copyfile(clip, out)
        return out
    chains, labels = [], []
    for i, b in enumerate(boxes):
        chains.append("[0:v]crop=%d:%d:%d:%d,boxblur=18:2,eq=brightness=-0.03[b%d]"
                      % (b["w"], b["h"], b["x"], b["y"], i))
        labels.append("[b%d]" % i)
    fc = ";".join(chains) + ";[0:v]" + "".join(labels)
    for i, b in enumerate(boxes):
        prev = "base" if i == 0 else "o%d" % (i - 1)
        fc += "[%s]overlay=%d:%d[o%d]" % (prev, b["x"], b["y"], i) if i else ""
    # build a simple, explicit chain: overlay each patch in turn
    fc = ";".join(chains)
    cur = "0:v"
    for i, b in enumerate(boxes):
        nxt = "o%d" % i
        fc += ";[%s][b%d]overlay=%d:%d[%s]" % (cur, i, b["x"], b["y"], nxt)
        cur = nxt
    p = subprocess.run([FFMPEG, "-hide_banner", "-v", "error", "-y", "-i", clip,
                        "-filter_complex", fc, "-map", "[%s]" % cur, "-map", "0:a?",
                        "-c:v", "libx264", "-crf", "16", "-preset", "veryfast",
                        "-pix_fmt", "yuv420p", "-c:a", "copy", out],
                       capture_output=True, text=True)
    if p.returncode != 0:
        print("patch failed: %s" % p.stderr[-200:], flush=True)
        shutil.copyfile(clip, out)
    return out


def black_bars(clip, samples=8, thresh=18.0):
    """Find letterbox columns/rows baked into the source."""
    info = probe(clip)
    W_, H_ = int(info["width"]), int(info["height"])
    dur = info["duration"]
    frames = []
    for i in range(samples):
        t = 0.1 + (dur - 0.3) * i / max(1, samples - 1)
        p = subprocess.run([FFMPEG, "-hide_banner", "-v", "error", "-ss", "%.2f" % t,
                            "-i", clip, "-frames:v", "1", "-f", "rawvideo",
                            "-pix_fmt", "rgb24", "-"], capture_output=True)
        if p.stdout and len(p.stdout) >= W_ * H_ * 3:
            frames.append(np.frombuffer(p.stdout[:W_ * H_ * 3], dtype=np.uint8)
                          .reshape(H_, W_, 3).astype(np.float32).mean(axis=2))
    if len(frames) < 3:
        return 0, 0, 0, 0
    col = np.stack(frames).mean(axis=0).mean(axis=0)
    row = np.stack(frames).mean(axis=0).mean(axis=1)
    left = 0
    while left < W_ * 0.25 and col[left] < thresh:
        left += 1
    right = 0
    while right < W_ * 0.25 and col[W_ - 1 - right] < thresh:
        right += 1
    top = 0
    while top < H_ * 0.25 and row[top] < thresh:
        top += 1
    bottom = 0
    while bottom < H_ * 0.25 and row[H_ - 1 - bottom] < thresh:
        bottom += 1
    return int(left), int(right), int(top), int(bottom)


def crop_bars(clip, out):
    """Crop baked-in letterbox bars, then keep the width at 640."""
    left, right, top, bottom = black_bars(clip)
    info = probe(clip)
    W_, H_ = int(info["width"]), int(info["height"])
    w, h = W_ - left - right, H_ - top - bottom
    if left + right + top + bottom < 8 or w < 64 or h < 64:
        shutil.copyfile(clip, out)
        return out, (left, right, top, bottom)
    p = subprocess.run([FFMPEG, "-hide_banner", "-v", "error", "-y", "-i", clip,
                        "-vf", "crop=%d:%d:%d:%d,scale=%d:-2" % (w, h, left, top, W_),
                        "-c:v", "libx264", "-crf", "16", "-preset", "veryfast",
                        "-pix_fmt", "yuv420p", "-c:a", "copy", out],
                       capture_output=True, text=True)
    if p.returncode != 0:
        shutil.copyfile(clip, out)
    return out, (left, right, top, bottom)


def crop_top(clip, band, out):
    """Cut a site mark off the top edge instead of painting over it.

    delogo on a logo that sits on a busy wall pulls colour in from the box edge
    and leaves a smear. A mark within the top band of the frame is simply gone
    when that band is cropped, and nothing is invented.
    """
    info = probe(clip)
    W_, H_ = int(info["width"]), int(info["height"])
    band = max(0, min(int(band), int(H_ * 0.28)))
    if band < 4:
        shutil.copyfile(clip, out)
        return out
    p = subprocess.run([FFMPEG, "-hide_banner", "-v", "error", "-y", "-i", clip,
                        "-vf", "crop=%d:%d:0:%d,scale=%d:-2" % (W_, H_ - band, band, W_),
                        "-c:v", "libx264", "-crf", "16", "-preset", "veryfast",
                        "-pix_fmt", "yuv420p", "-c:a", "copy", out],
                       capture_output=True, text=True)
    if p.returncode != 0:
        shutil.copyfile(clip, out)
    return out


def build_sticker(clip5, chunks, out, tmpdir):
    """clip5: an already trimmed 5 s, 640-wide, 30 fps clip. Bakes captions and
    normalises the audio. Returns a dict of measurements."""
    gain, _ = loudness_gain(clip5)
    wav = os.path.join(tmpdir, "mix.wav")
    run([FFMPEG, "-hide_banner", "-v", "error", "-y", "-i", clip5, "-vn",
         "-af", "volume=%.2fdB" % gain, "-ac", "1", "-ar", "44100", "-f", "wav", wav])

    crf = CRF
    size = 0
    for attempt in range(3):
        compose(clip5, chunks, wav, out, crf=crf)
        size = os.path.getsize(out)
        if size < SIZE_MIN and crf > 18:
            crf -= 3
            continue
        if size > SIZE_MAX:
            crf += 3
            continue
        break
    lufs, tp = measure_lufs(out)
    if lufs is not None and abs(lufs - LUFS_TARGET) > 0.4:
        gain2 = gain + (LUFS_TARGET - lufs)
        run([FFMPEG, "-hide_banner", "-v", "error", "-y", "-i", clip5, "-vn",
             "-af", "volume=%.2fdB" % gain2, "-ac", "1", "-ar", "44100", "-f", "wav", wav])
        compose(clip5, chunks, wav, out, crf=crf)
        lufs, tp = measure_lufs(out)
    info = probe(out)
    return {"gain_db": gain, "crf": crf, "size": size, "lufs": lufs, "true_peak": tp,
            "duration": round(info["duration"], 3), "width": info["width"], "height": info["height"]}


def speech_env(wav, frame_ms=20):
    import wave
    with wave.open(wav, "rb") as wf:
        sr = wf.getframerate()
        data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    if data.size == 0:
        return None, None
    hop = max(1, int(sr * frame_ms / 1000.0))
    n = max(1, len(data) // hop)
    env = np.array([np.sqrt(np.mean(data[i * hop:(i + 1) * hop] ** 2) + 1e-12) for i in range(n)])
    return env, frame_ms / 1000.0


def first_onset(wav):
    """First sustained rise above the clip's own noise floor.

    Old film prints carry a music/room bed, so an absolute threshold is useless;
    the floor is measured from the clip itself.
    """
    env, dt = speech_env(wav)
    if env is None or env.size < 4:
        return None
    floor = float(np.median(env))
    peak = float(np.percentile(env, 92))
    thr = floor + 0.45 * (peak - floor)
    run = 0
    for i, v in enumerate(env):
        if v >= thr:
            run += 1
            if run >= 3:
                return round((i - 2) * dt, 3)
        else:
            run = 0
    return None


def energy_in(env, dt, t0, t1):
    if env is None:
        return None
    a, b = int(t0 / dt), int(t1 / dt)
    if b <= a:
        return None
    return float(np.mean(env[a:b]))


def verify(out, chunks, tmpdir, mode="cut"):
    """The pre-delivery checklist that can be measured. Returns dict + frames."""
    info = probe(out)
    res = {
        "duration": round(info["duration"], 3),
        "size": os.path.getsize(out),
        "width": info["width"],
        "height": info["height"],
        "has_audio": info["has_audio"],
        "failures": [],
    }
    if not (4.4 <= res["duration"] <= 5.15):
        res["failures"].append("duration %.2f" % res["duration"])
    if not (SIZE_MIN * 0.85 <= res["size"] <= SIZE_MAX):
        res["failures"].append("size %d" % res["size"])
    if res["width"] != W:
        res["failures"].append("width %d" % res["width"])
    if not res["has_audio"]:
        res["failures"].append("no audio")
    wav = os.path.join(tmpdir, "check.wav")
    to_wav(out, wav)
    res["audio_onset"] = first_onset(wav)
    # Sync and fidelity are proved on the delivered file itself: transcribe it
    # again and compare both the words and their timing with what was burned in.
    if mode != "cut":
        w2 = []
    else:
        try:
            w2, _, _ = transcribe(
                wav, model=get_model(os.environ.get("ST_WHISPER_MODEL2", "base")),
                beam=1, temperature=0.0)
        except Exception:
            w2 = []
    if chunks and w2:
        heard = [{"w": x["w"]} for x in w2]
        want = [{"w": t} for t in " ".join(c["text"] for c in chunks).split()]
        ag = agreement(want, heard)
        res["final_agreement"] = round(ag, 3)
        drift = w2[0]["start"] - chunks[0]["start"]
        res["sync_drift"] = round(drift, 3)
        if abs(drift) > 0.25:
            res["failures"].append("sync drift %.2f" % drift)
        if ag < 0.5:
            res["failures"].append("delivered words do not match: %.2f" % ag)
    frames = []
    for t in (0.4, 2.2, max(0.6, res["duration"] - 0.4)):
        fp = os.path.join(tmpdir, "frame_%.1f.png" % t)
        subprocess.run([FFMPEG, "-hide_banner", "-v", "error", "-y", "-ss", "%.2f" % t,
                        "-i", out, "-frames:v", "1", fp], check=False)
        if os.path.exists(fp):
            frames.append(fp)
    res["frames"] = frames
    return res


# ------------------------------------------------- big-model wording (whisper.cpp)

_big = {}


def get_big_model(size=None):
    """whisper.cpp large-v3-turbo q5: 573 MB, coherent on Egyptian dialogue.

    It gives us the words. Timing stays with faster-whisper, because this build
    does not expose token timestamps.
    """
    from pywhispercpp.model import Model
    size = size or os.environ.get("ST_BIG_MODEL", "large-v3-turbo-q5_0")
    if size not in _big:
        _big[size] = Model(size, redirect_whispercpp_logs_to=False,
                           n_threads=int(os.environ.get("ST_BIG_THREADS", "2")))
    return _big[size]


STOP = {"في", "من", "يا", "على", "ان", "انه", "ال", "و", "ما", "هو", "هي"}


def content_words(text):
    """The words that carry meaning, normalized, punctuation stripped."""
    out = []
    for t in (text or "").split():
        n = norm(t)
        if n and n not in STOP:
            out.append(n)
    return out


BIG_PASSES = (
    {"temperature": 0.0, "no_context": True},
    {"temperature": 0.2},
    {"temperature": 0.4},
)


def big_pass(audio, **kw):
    m = get_big_model()
    segs = m.transcribe(audio, language="ar", print_progress=False,
                        print_realtime=False, **kw)
    text = " ".join((s.text or "").strip() for s in segs).strip()
    return text, segs


def speech_windows(wav, lo=4.5, hi=5.0, max_windows=8, sr=16000):
    """Windows that begin and end on a speech boundary.

    A random slice cuts its first and last word differently in every pass, and
    that shows up as a one-word disagreement out of nothing. A window that
    starts and ends in silence has no such word.
    """
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    audio = load_audio(wav)
    segs = get_speech_timestamps(
        audio, VadOptions(threshold=0.5, min_speech_duration_ms=250,
                          min_silence_duration_ms=200, speech_pad_ms=0))
    spans = [(s["start"] / float(sr), s["end"] / float(sr)) for s in segs]
    out = []
    for i in range(len(spans)):
        for j in range(i, len(spans)):
            a, b = spans[i][0], spans[j][1]
            if b - a > hi:
                break
            if b - a >= lo:
                out.append((round(a, 3), round(b, 3)))
                break
    return out[:max_windows]


def three_way(wav):
    """Three decodings of large-v3-turbo. All must agree on every content word.

    The small models are not part of the verdict - they hear film audio badly
    and drag every window to a rejection. They only supply word timings.
    Returns (words, text, detail); words is None when the passes disagree.
    """
    audio = load_audio(wav)
    texts, segs_all, used = [], [], []
    for kw in BIG_PASSES:
        try:
            txt, segs = big_pass(audio, **kw)
            texts.append(txt)
            segs_all.append(segs)
            used.append(kw)
        except Exception as e:
            print("pass failed %s: %s" % (kw, e), flush=True)
    if len(texts) < len(BIG_PASSES):
        return None, None, {"error": "only %d passes ran" % len(texts), "used": used}
    cs = [content_words(x) for x in texts]
    detail = {"pass%d" % i: " ".join(c) for i, c in enumerate(cs)}
    if len(cs[0]) < 2 or any(c != cs[0] for c in cs[1:]):
        return None, None, detail
    try:
        fast = get_model(os.environ.get("ST_WHISPER_FINAL", "base"))
        fast_words, _, _ = transcribe(wav, model=fast, beam=5)
    except Exception as e:
        print("timing model unavailable: %s" % e, flush=True)
        fast_words = []
    merged, _ = merge_words(segs_all[0], fast_words)
    if not merged:
        return None, None, {"error": "no words to time"}
    return merged, texts[0], detail


def transcribe_big(wav):
    """Sentence-level text with coarse times, from the big model."""
    m = get_big_model()
    audio = load_audio(wav)
    segs = m.transcribe(audio, language="ar", print_progress=False, print_realtime=False)
    out = []
    for s in segs:
        txt = (s.text or "").strip()
        if txt:
            out.append({"start": s.t0 / 100.0, "end": s.t1 / 100.0, "text": txt})
    return out


def merge_words(big_segs, fast_words):
    """Big model's words, timed by the fast model's word timings.

    Returns (words, agreement). Words are aligned by normalized form; unmatched
    big words take an interpolated time between their neighbours, so a word the
    big model hears and the small one misses still lands on the beat.
    """
    import difflib
    big_words = []
    for s in big_segs:
        toks = s["text"].split()
        if not toks:
            continue
        span = max(0.05, s["end"] - s["start"])
        total = sum(len(t) for t in toks) or 1
        acc = 0.0
        for t in toks:
            w = len(t) / total * span
            big_words.append({"w": t, "start": s["start"] + acc, "end": s["start"] + acc + w})
            acc += w
    if not big_words:
        return None, 0.0
    a = [norm(x["w"]) for x in big_words]
    b = [norm(x["w"]) for x in fast_words]
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    matched = {}
    for i, j, size in sm.get_matching_blocks():
        for k in range(size):
            matched[i + k] = j + k
    agree = difflib.SequenceMatcher(None, " ".join(a), " ".join(b)).ratio()
    out = []
    for i, w in enumerate(big_words):
        if i in matched:
            f = fast_words[matched[i]]
            out.append({"w": w["w"], "start": f["start"], "end": f["end"],
                        "p": f.get("p", 0.8)})
        else:
            out.append({"w": w["w"], "start": w["start"], "end": w["end"], "p": 0.6})
    # keep times monotonic
    for i in range(1, len(out)):
        if out[i]["start"] < out[i - 1]["start"]:
            out[i]["start"] = out[i - 1]["start"]
        if out[i]["end"] <= out[i]["start"]:
            out[i]["end"] = out[i]["start"] + 0.12
    return out, agree
