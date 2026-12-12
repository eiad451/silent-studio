"""Renderer: he supplies the moment and the line; we supply the craft.

The finder asks a free app to verify Egyptian dialect by ear, which is the part
that kept failing. Here the words are his, so there is nothing to verify - only
framing, grade, caption style and export.
"""
import os
import tempfile

from . import pipeline as P


def even_words(caption, dur):
    """Word times spread across the clip, weighted by word length."""
    words = [w for w in (caption or "").split() if w.strip()]
    if not words:
        return []
    weights = [max(1, len(w)) for w in words]
    total = float(sum(weights))
    a, b = 0.18, max(0.6, dur - 0.18)
    span = b - a
    out, acc = [], 0.0
    for w, wt in zip(words, weights):
        s = a + span * acc / total
        acc += wt
        e = a + span * acc / total
        out.append({"w": w, "start": round(s, 3), "end": round(e, 3), "p": 0.99})
    return out


class RenderError(Exception):
    """A failure with a code the page turns into one Arabic sentence."""

    def __init__(self, code):
        super().__init__(code)
        self.code = code


def render(src, start, end, caption, out_dir=None, crop=None, log=print):
    """src: a local file or an http(s) url. start/end: seconds. caption: his line."""
    start = float(start)
    dur = max(4.5, min(5.0, float(end) - start))
    tmp = tempfile.mkdtemp(prefix="rnd_")
    clip = os.path.join(tmp, "clip5.mp4")
    log("cut %.2f +%.2f" % (start, dur))
    try:
        P.extract(src, start, dur, clip)
    except Exception as e:
        log("extract failed: %s" % e)
        raise RenderError("source")
    if not os.path.exists(clip) or os.path.getsize(clip) < 1000:
        raise RenderError("source")
    info = P.probe(clip)
    if not info or info.get("duration", 0) < 0.5:
        raise RenderError("range")
    if not info.get("has_audio"):
        raise RenderError("noaudio")
    try:
        clip, bars = P.crop_bars(clip, os.path.join(tmp, "bars.mp4"))
        log("bars cropped: %s" % (bars,))
    except AttributeError:
        log("bars: cropper unavailable")
    real = P.probe(clip)["duration"]
    words = even_words(caption, real)
    chunks = P.make_chunks(words, 0.0, real)
    if not chunks:
        return None, "empty caption"
    try:
        marks = P.bright_block_marks(clip) or P.detect_logos(clip)
    except AttributeError:
        marks = []
    if marks:
        log("marks: %s" % marks)
        H = P.probe(clip)["height"]
        top = [m for m in marks if m["corner"] in ("tl", "tr") and m["y"] <= H * 0.12]
        band = 0
        if crop is not None and int(crop) > 0:
            band = int(crop)
        elif top:
            # the master prompt's own rule: crop the top strip a site mark sits in
            band = min(int(H * 0.18), max(m["y"] + m["h"] for m in top) + 6)
        if band:
            log("cropping top %d px" % band)
            clip = P.crop_top(clip, band, os.path.join(tmp, "crop.mp4"))
            marks = [m for m in marks if m not in top]
        if marks:
            clip = P.patch_marks(clip, marks, os.path.join(tmp, "clean.mp4"))
    out = os.path.join(tmp, "out.mp4")
    meas = P.build_sticker(clip, chunks, out, tmp)
    ver = P.verify(out, chunks, tmp, mode="render")
    if ver["failures"]:
        log("verify: %s" % ver["failures"])
        raise RenderError("build")
    out_dir = out_dir or os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "stickers")
    os.makedirs(out_dir, exist_ok=True)
    import shutil, time
    name = "%s-render.mp4" % time.strftime("%Y%m%d-%H%M%S")
    final = os.path.join(out_dir, name)
    shutil.copyfile(out, final)
    return {
        "file": final,
        "name": name,
        "text": " ".join(c["text"] for c in chunks),
        "chunks": chunks,
        "measurements": meas,
        "checks": {k: v for k, v in ver.items() if k != "frames"},
        "frames": ver["frames"],
        "marks_removed": marks,
    }, None
