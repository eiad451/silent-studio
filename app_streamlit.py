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
        items = gallery().get("items", [])[:3]
        if items:
            st.session_state.hist.append(("assistant", "الشغل الجديد جاهز.", items))
        else:
            st.session_state.hist.append(("assistant", "تمام، اكتب عايز إيه.", []))

    for role, text, files in st.session_state.hist:
        with st.chat_message(role):
            if text:
                st.write(text)
            for f in files:
                if isinstance(f, dict) and f.get("name"):
                    st.video(RAW + f["name"])
                    st.markdown("[حمّل](%s%s)" % (RAW, f["name"]))
                elif isinstance(f, str) and os.path.exists(f):
                    st.video(f)
                    with open(f, "rb") as fh:
                        st.download_button("حمّل", fh.read(), file_name=os.path.basename(f),
                                           mime="video/mp4", key="dl_" + os.path.basename(f))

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
            deliver.publish_to_repo(item)
            st.session_state.hist.append(("assistant", "خد.", [item["file"]]))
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
            for m in made:
                deliver.publish_to_repo(m)
            st.session_state.hist.append(("assistant", brain.reply(msg, made) or "خد.", [m["file"] for m in made]))
    st.rerun()


main()
