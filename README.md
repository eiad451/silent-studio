---
title: Silent Studio
emoji: 🎬
colorFrom: gray
colorTo: gray
sdk: gradio
app_file: app.py
pinned: false
short_description: ملصقات فيديو ٥ ثواني بالعربي
---

# Silent Studio

An app that makes 5-second Arabic sticker clips by itself: it finds an Egyptian
scene, cuts the funniest clean window, burns the spoken words on screen in
Rakkas, adds the «S i l e n t» mark, normalises the audio to -16 LUFS and hands
back an H.264 file that WhatsApp takes as a voice sticker.

Everything runs on free infrastructure, with no card and nothing that expires.
Site: https://silent-ink.pages.dev

## What lives where

| Piece | Where | What keeps it alive |
|---|---|---|
| The worker (makes stickers on a schedule) | GitHub Actions, `.github/workflows/autonomous.yml` | Free minutes on a public repo; the run commits its own state, so the repo stays active and the schedule is never disabled for inactivity |
| The chat page (Arabic, one page) | Hugging Face Space, `app.py` | Free CPU Space; the worker pings it on every run so it never goes cold for long |
| The stickers + gallery | `stickers/`, `docs/` in this repo, served by GitHub Pages | Part of the repo |
| Delivery | Google Drive, through an Apps Script web app on the owner's own account (`DRIVE_WEBHOOK`) | Google's own free Apps Script quota |

Nothing here depends on a trial, a credit or a paid tier. If the Space ever
disappears, the whole app is this repo: point a new Space at it and it is back.

## How a sticker is made

1. **Source.** archive.org advancedsearch by Arabic title and `mediatype:movies`,
   plus a seed list of Egyptian films and plays. Only the window it needs is
   downloaded (ffmpeg seeks over HTTP), never the whole film.
2. **Words.** faster-whisper with word timestamps, twice: a wide pass over 20 s,
   then a bigger model over the exact 5 s that will ship. A line only ships when
   both passes agree on the words.
3. **Pick.** Candidate windows are ranked by audience reaction (laughter and
   applause detected as loud, spectrally flat bursts against the clip's own noise
   floor), by a punchline landing inside the window, and by confidence. The AI
   layer, when a key is present, chooses the funniest of the shortlist.
4. **Render.** Rakkas through PIL with `layout_engine=RAQM` and
   `direction='rtl'` on the raw string. No arabic_reshaper, no libass, no
   per-glyph hacks.
5. **Encode.** 640 wide, H.264 CRF 24, AAC 96k mono, faststart, loudness corrected
   to -16 LUFS with a plain gain so audio stays sample-aligned to picture.
6. **Check.** The delivered MP4 is measured and re-transcribed. Duration, size,
   width, audio, word fidelity and caption timing all have to pass, or the
   sticker is thrown away and the next candidate is tried.

## The AI layer is optional

`studio/brain.py` talks to a free Gemini key when `GEMINI_API_KEY` is set. It
picks between candidate lines, gives a second opinion on a transcription, writes
a two-word caption for a silent action beat, and parses what the owner typed into
pipeline parameters. Every function returns `None` on a missing key, an
exhausted quota or any error, and the pipeline answers deterministically instead.
The AI can improve a sticker; it can never stop one being made.

The specialist system prompt and the production spec live in `config/` as files
on the server, loaded at runtime. The key lives in host secrets, never in this
repo and never in the page.

## Secrets

| Name | What it is |
|---|---|
| `GEMINI_API_KEY` | free Google AI Studio key (optional) |
| `DRIVE_WEBHOOK` | Apps Script web app URL that files the sticker in Drive |
| `DRIVE_WEBHOOK_TOKEN` | shared token the script checks |

`vars.SPACE_URL` (repo variable) is the Space address the worker pings.

## Running it by hand

```bash
pip install -r requirements.txt
python -m studio.cli --count 3            # autonomous batch
python -m studio.cli --upload clip.mp4    # style one of his own videos
python app.py                             # the chat page on :7860
```

`ffmpeg` must be on PATH. Models download on first use into the Hugging Face
cache; nothing model-sized is vendored here.
