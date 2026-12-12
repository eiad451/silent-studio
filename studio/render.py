"""Caption rendering for Silent stickers: PIL + RAQM, RTL, scrim band, mark.

Rules from the pipeline spec that this file enforces:
- Rakkas, drawn with PIL's RAQM layout engine and direction='rtl' on the raw
  string. No arabic_reshaper, no python-bidi, no libass.
- White fill, thin dark outline, light shadow, on a dark transparent band that
  fades out at the sides, in the lower third.
- 80 ms scale + slide in, 80 ms out. No flash.
- «S i l e n t» mark, small, letterspaced, white 70%, bottom-left, 16 px in.
"""
import os
import numpy as np
import os
from PIL import Image, ImageDraw, ImageFont, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(os.path.dirname(HERE), "assets")
FONT_PATH = os.path.join(ASSETS, "Rakkas-Regular.ttf")

MARK_TEXT = "S i l e n t"
MARK_ALPHA = 179  # 70%
MARK_SIZE = 17
MARK_MARGIN = 16


def _font(size):
    return ImageFont.truetype(FONT_PATH, size, layout_engine=ImageFont.Layout.RAQM)


def _draw_probe():
    return ImageDraw.Draw(Image.new("RGBA", (8, 8)))


def text_width(text, font):
    d = _draw_probe()
    box = d.textbbox((0, 0), text, font=font, direction="rtl", language="ar")
    return box[2] - box[0], box


def fit_one_line(text, max_w, size):
    font = _font(size)
    w, _ = text_width(text, font)
    return w <= max_w, font, w


def layout_caption(text, W, H, max_w):
    """Return (lines, font, size). Prefers one line at the spec size."""
    base = int(min(94, max(56, round(H * 0.235))))
    size = base
    while size >= 56:
        ok, font, _ = fit_one_line(text, max_w, size)
        if ok:
            return [text], font, size
        size -= 2
    # still too wide: two lines at a smaller size
    words = text.split()
    best = None
    for split in range(1, len(words)):
        a, b = " ".join(words[:split]), " ".join(words[split:])
        s = int(base * 0.78)
        while s >= 44:
            f = _font(s)
            wa, _ = text_width(a, f)
            wb, _ = text_width(b, f)
            if wa <= max_w and wb <= max_w:
                best = ([a, b], f, s)
                break
            s -= 2
        if best:
            return best
    f = _font(44)
    return [text], f, 44


def render_text_block(lines, font, size, padding=14, stroke=3):
    """Render the caption as an RGBA block: outline + soft shadow + white fill."""
    d0 = _draw_probe()
    widths, heights = [], []
    for ln in lines:
        box = d0.textbbox((0, 0), ln, font=font, direction="rtl", language="ar")
        widths.append(box[2] - box[0])
        heights.append(box[3] - box[1])
    bw = max(widths) + padding * 2 + stroke * 2
    line_gap = int(size * 0.12)
    bh = sum(heights) + line_gap * (len(lines) - 1) + padding * 2 + stroke * 2

    text_layer = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    d = ImageDraw.Draw(text_layer)
    y = padding
    for ln, hh in zip(lines, heights):
        d.text(
            (bw // 2, y),
            ln,
            font=font,
            fill=(255, 255, 255, 255),
            anchor="ma",
            direction="rtl",
            language="ar",
            stroke_width=stroke,
            stroke_fill=(0, 0, 0, 235),
        )
        y += hh + line_gap

    shadow = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    ds = ImageDraw.Draw(shadow)
    y = padding + 3
    for ln, hh in zip(lines, heights):
        ds.text(
            (bw // 2, y),
            ln,
            font=font,
            fill=(0, 0, 0, 150),
            anchor="ma",
            direction="rtl",
            language="ar",
        )
        y += hh + line_gap
    shadow = shadow.filter(ImageFilter.GaussianBlur(4))

    out = Image.alpha_composite(shadow, text_layer)
    return out


def make_band(W, H, band_h, alpha=118, side_fade=70, top_fade=26):
    """Dark transparent band that fades out at the sides and along its top edge."""
    band = np.zeros((band_h, W, 4), dtype=np.float32)
    xs = np.arange(W, dtype=np.float32)
    side = np.clip(
        np.minimum(xs / side_fade, (W - 1 - xs) / side_fade), 0.0, 1.0
    )
    ys = np.arange(band_h, dtype=np.float32)
    top = np.clip(ys / top_fade, 0.0, 1.0)
    a = alpha * side[None, :] * top[:, None]
    band[:, :, 0:3] = 0.0
    band[:, :, 3] = a
    return Image.fromarray(band.astype(np.uint8), "RGBA")


def render_mark(H):
    font = _font(MARK_SIZE)
    d0 = _draw_probe()
    box = d0.textbbox((0, 0), MARK_TEXT, font=font)
    w, h = box[2] - box[0] + 8, box[3] - box[1] + 8
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.text((4 - box[0], 4 - box[1]), MARK_TEXT, font=font, fill=(255, 255, 255, MARK_ALPHA))
    return img


class CaptionComposer:
    """Composites scrim + mark + animated caption onto each frame."""

    def __init__(self, W, H, chunks, fps, duration):
        self.W, self.H, self.fps = W, H, fps
        self.chunks = chunks
        self.duration = duration
        self.max_w = int(W * 0.84)

        self.caption_size = None
        band_h = int(min(H * 0.46, H * 0.5))
        self.band_h = band_h
        self.band = make_band(W, H, band_h)
        self.band_y = H - band_h
        # No mark of ours on the clip: his rule is that no site or channel mark
        # appears anywhere, and that includes ours. ST_MARK=1 restores it.
        self.mark = render_mark(H) if os.environ.get("ST_MARK", "0") == "1" else None
        self.mark_xy = (MARK_MARGIN, H - MARK_MARGIN - (self.mark.height if self.mark else 0))

        self.blocks = []
        for c in chunks:
            lines, font, size = layout_caption(c["text"], W, H, self.max_w)
            block = render_text_block(lines, font, size)
            self.blocks.append(block)
            if self.caption_size is None:
                self.caption_size = size
        # fixed baseline: bottom of the last line sits this far above the frame bottom
        self.block_bottom = H - 44

    def _static_overlay(self):
        ov = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        ov.alpha_composite(self.band, (0, self.band_y))
        if self.mark is not None:
            ov.alpha_composite(self.mark, self.mark_xy)
        return ov

    def composite(self, rgb_bytes, n):
        t = n / self.fps
        frame = Image.frombytes("RGB", (self.W, self.H), rgb_bytes).convert("RGBA")
        frame.alpha_composite(self._static_overlay())

        idx = None
        for i, c in enumerate(self.chunks):
            if c["start"] - 0.001 <= t <= c["end"]:
                idx = i
                break
        if idx is not None:
            c = self.chunks[idx]
            block = self.blocks[idx]
            local = t - c["start"]
            remain = c["end"] - t
            anim = 0.08
            if local < anim:
                p = local / anim
            elif remain < anim:
                p = max(0.0, remain / anim)
            else:
                p = 1.0
            p = max(0.0, min(1.0, p))
            ease = 1 - (1 - p) ** 2
            scale = 0.94 + 0.06 * ease
            dy = int(round(6 * (1 - ease)))
            alpha = int(round(255 * ease))
            if alpha > 0:
                w = max(1, int(round(block.width * scale)))
                h = max(1, int(round(block.height * scale)))
                img = block.resize((w, h), Image.LANCZOS) if (w, h) != block.size else block
                if alpha < 255:
                    a = img.getchannel("A").point(lambda v: v * alpha // 255)
                    img = img.copy()
                    img.putalpha(a)
                x = (self.W - w) // 2
                y = self.block_bottom - h + dy
                frame.alpha_composite(img, (x, y))
        return frame.convert("RGB").tobytes()
