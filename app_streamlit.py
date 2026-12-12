"""Silent Studio — one Arabic chat page on Streamlit.

He types what he wants, it makes the stickers and hands them back in the same
conversation. A video he uploads is styled with the same pipeline.
"""
import json
import os
import urllib.request

import streamlit as st

# This host gives the app 1 GB of RAM, so the models are chosen to fit: a small
# wide pass, a tiny cross-check pass, and a small pass on the 5 s that ships.
os.environ.setdefault("ST_WHISPER_MODEL", "base")
os.environ.setdefault("ST_WHISPER_MODEL2", "tiny")
os.environ.setdefault("ST_WHISPER_FINAL", "base")
os.environ.setdefault("ST_OUT", "/tmp/silent-stickers")

from studio import brain, deliver, worker

st.set_page_config(page_title="Silent Studio", page_icon="🎬", layout="centered")

GALLERY = os.environ.get(
    "ST_GALLERY_URL",
    "https://raw.githubusercontent.com/eiad451/silent-studio/main/docs/gallery.json")
RAW = "https://raw.githubusercontent.com/eiad451/silent-studio/main/docs/stickers/"

CSS = """
<style>
  .block-container {max-width: 720px; padding-top: 1.2rem;}
  h1 {letter-spacing: 8px; text-align:center; font-size: 26px; margin-bottom:0}
  .sub {text-align:center; opacity:.55; font-size:12px; margin-bottom:14px}
  [data-testid="stChatMessage"] {background: #14141a;}
  #MainMenu, footer {visibility: hidden;}
</style>
"""


@st.cache_data(ttl=300)
def gallery():
    try:
        with urllib.request.urlopen(GALLERY, timeout=15) as r:
            return json.loads(r.read().decode())
    except Exception:
        return {"items": []}


def show_sticker(path, text):
    st.video(path)
    with open(path, "rb") as f:
        st.download_button("حمّل الملصق", f.read(), file_name=os.path.basename(path),
                           mime="video/mp4", key="dl_" + os.path.basename(path))
    if text:
        st.caption(text)


def main():
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown("<h1>S i l e n t</h1>", unsafe_allow_html=True)
    st.markdown('<div class="sub">استوديو الملصقات</div>', unsafe_allow_html=True)

    if "hist" not in st.session_state:
        st.session_state.hist = []
    if "boot" not in st.session_state:
        st.session_state.boot = True
        items = gallery().get("items", [])[:3]
        if items:
            st.session_state.hist.append(
                ("assistant", "الشغل الجديد جاهز يا ريس. خد.", items))
        else:
            st.session_state.hist.append(
                ("assistant", "تمام يا ريس. اكتب عايز إيه وأنا أعمل الملصقات.", []))

    for role, text, files in st.session_state.hist:
        with st.chat_message(role):
            if text:
                st.write(text)
            for f in files:
                if isinstance(f, dict) and f.get("name"):
                    st.video(RAW + f["name"])
                    st.caption(f.get("text", ""))
                    st.markdown("[حمّل](%s%s)" % (RAW, f["name"]))
                elif isinstance(f, str) and os.path.exists(f):
                    show_sticker(f, "")

    up = st.file_uploader("فيديو من عندك", type=["mp4", "mov", "m4v", "webm"])
    msg = st.chat_input("اكتب هنا… «اعملي 5 ملصقات من مسرح مصر»")

    if up is not None:
        tmp = os.path.join("/tmp", "up_" + up.name)
        with open(tmp, "wb") as f:
            f.write(up.getbuffer())
        st.session_state.hist.append(("user", "الفيديو ده", []))
        with st.spinner("بقص وأكتب على الفيديو…"):
            item, err = worker.style_upload(tmp)
        if item:
            deliver.publish_to_repo(item)
            st.session_state.hist.append(("assistant", "خد يا ريس، نفس الستايل.", [item["file"]]))
        else:
            st.session_state.hist.append(
                ("assistant", "الفيديو ده مش طالع منه حاجة تنفع. ابعت جزء فيه الكلام.", []))
        st.rerun()

    if msg:
        st.session_state.hist.append(("user", msg, []))
        req = brain.parse_request(msg) or brain.parse_request_fallback(msg)
        intent = (req.get("intent") or "make").lower()
        if intent == "status":
            st_state = worker.load_state()
            n = len(st_state.get("stickers", []))
            st.session_state.hist.append(
                ("assistant", "عندك %d ملصق. تحب أعمل كام واحد؟" % n, []))
        elif intent == "ask":
            st.session_state.hist.append(
                ("assistant", req.get("question") or "تحب أعمل كام ملصق ومن أنهي حاجة؟", []))
        elif intent == "other":
            st.session_state.hist.append(
                ("assistant", "ده شغل ملصقات بس يا ريس. قولي عايز ملصقات من إيه.", []))
        else:
            count = max(1, min(int(req.get("count") or 3), 6))
            with st.spinner("بشتغل… اختار مشهد، قص، كتب الكلام، وظبط الصوت."):
                made, errors = worker.make_batch(count=count, query=req.get("query") or None)
            if not made:
                st.session_state.hist.append(
                    ("assistant", "مفيش مشهد نضف دلوقتي. بجرب مصدر تاني.", []))
            else:
                for m in made:
                    deliver.publish_to_repo(m)
                files = [m["file"] for m in made]
                line = brain.reply(msg, made) or "خد يا ريس."
                st.session_state.hist.append(("assistant", line, files))
        st.rerun()


main()
