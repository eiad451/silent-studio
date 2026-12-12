"""Silent Studio — one Arabic chat page. One column, one input, nothing else."""
import json
import os
import urllib.request

import streamlit as st

# This host gives the app 1 GB of RAM. Timing comes from a small faster-whisper
# model; the words come from whisper.cpp large-v3-turbo, which is what reads
# Egyptian dialogue.
os.environ.setdefault("ST_WHISPER_MODEL", "tiny")
os.environ.setdefault("ST_WHISPER_MODEL2", "tiny")
os.environ.setdefault("ST_WHISPER_FINAL", "tiny")
os.environ.setdefault("ST_OUT", "/tmp/silent-stickers")

from studio import brain, deliver, worker

st.set_page_config(page_title="Silent", page_icon="🎬", layout="centered")

GALLERY = os.environ.get(
    "ST_GALLERY_URL",
    "https://raw.githubusercontent.com/eiad451/silent-studio/main/docs/gallery.json")
RAW = "https://raw.githubusercontent.com/eiad451/silent-studio/main/docs/stickers/"

CSS = """
<style>
  .block-container {max-width: 640px; padding-top: 2.2rem;}
  h1 {letter-spacing: 10px; text-align:center; font-size: 22px; font-weight:500;
      opacity:.85; margin-bottom: 18px}
  [data-testid="stChatMessage"] {background: transparent; padding: .35rem 0;}
  #MainMenu, footer, header {visibility: hidden;}
  [data-testid="stVideo"] {display:flex; justify-content:center; background:transparent !important}
  [data-testid="stVideo"] video {width:260px !important; height:260px !important;
      object-fit:cover !important; border-radius:16px; background:#000}
  .clip {display:flex; flex-direction:column; align-items:center; gap:8px; margin:6px 0 2px}
  .clip video {width:260px; height:260px; object-fit:cover; border-radius:16px;
               background:#000; display:block}
  .clip a.get {font-size:13px; text-decoration:none; color:#0b0b0d; background:#f2f2f4;
               padding:8px 16px; border-radius:10px; font-weight:600}
</style>
"""


@st.cache_data(ttl=300)
def gallery():
    try:
        with urllib.request.urlopen(GALLERY, timeout=15) as r:
            return json.loads(r.read().decode())
    except Exception:
        return {"items": []}


def main():
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown("<h1>S i l e n t</h1>", unsafe_allow_html=True)

    if "hist" not in st.session_state:
        st.session_state.hist = []
    if "boot" not in st.session_state:
        st.session_state.boot = True
        st.session_state.hist.append(("assistant", "تمام، اكتب عايز إيه.", []))

    for role, text, files in st.session_state.hist:
        with st.chat_message(role):
            if text:
                st.write(text)
            for f in files:
                url = None
                if isinstance(f, dict):
                    url = f.get("url") or (RAW + f["name"] if f.get("name") else None)
                elif isinstance(f, tuple) and len(f) == 2:
                    url = f[1]
                elif isinstance(f, str) and f.startswith("http"):
                    url = f
                if url:
                    st.markdown(
                        '<div class="clip"><video src="%s" controls playsinline preload="metadata">'
                        '</video><a class="get" href="%s" download>حمّل</a></div>' % (url, url),
                        unsafe_allow_html=True)
                elif isinstance(f, str) and os.path.exists(f):
                    st.video(f)

    prompt = st.chat_input("اكتب…", accept_file=True,
                           file_type=["mp4", "mov", "m4v", "webm"])
    if not prompt:
        return

    upload = prompt.files[0] if getattr(prompt, "files", None) else None
    msg = (prompt.text or "").strip()

    if upload is not None:
        st.session_state.hist.append(("user", "خد الفيديو ده", []))
        tmp = os.path.join("/tmp", "up_" + upload.name)
        with open(tmp, "wb") as f:
            f.write(upload.getbuffer())
        with st.spinner("بشتغل…"):
            item, err = worker.style_upload(tmp)
        if item:
            d = deliver.to_drive(item["file"], caption=item.get("caption") or "")
            note = "خد."
            if d and d.get("ok") and d.get("url"):
                note += "\n\nمحفوظ في درايف: " + d["url"]
            st.session_state.hist.append(("assistant", note, [item["file"]]))
        else:
            st.session_state.hist.append(("assistant", "الفيديو ده مش طالع منه حاجة. ابعت جزء فيه الكلام.", []))
        st.rerun()

    if not msg:
        return
    st.session_state.hist.append(("user", msg, []))
    req = brain.parse_request(msg) or brain.parse_request_fallback(msg)
    intent = (req.get("intent") or "make").lower()

    if intent == "status":
        n = len(worker.load_state().get("stickers", []))
        st.session_state.hist.append(("assistant", "عندك %d ملصق." % n, []))
    elif intent == "ask":
        st.session_state.hist.append(("assistant", req.get("question") or "كام ملصق ومن إيه؟", []))
    elif intent == "other":
        st.session_state.hist.append(("assistant", "أنا للملصقات بس. عايز ملصقات من إيه؟", []))
    else:
        count = max(1, min(int(req.get("count") or 3), 6))
        with st.spinner("بشتغل…"):
            made, errors = worker.make_batch(count=count, query=req.get("query") or None)
        if not made:
            st.session_state.hist.append(("assistant", "مفيش مشهد نضف دلوقتي.", []))
        else:
            urls = [m["file"] for m in made]
            saved = []
            for m in made:
                d = deliver.to_drive(m["file"], caption=m.get("caption") or "")
                if d and d.get("ok") and d.get("url"):
                    saved.append(d["url"])
            note = brain.reply(msg, made) or "خد."
            if saved:
                note += "\n\nمحفوظ في درايف: " + " · ".join(saved)
            st.session_state.hist.append(("assistant", note, urls))
    st.rerun()


main()
