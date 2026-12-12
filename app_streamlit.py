"""Silent Studio - he picks the moment and types the line; the page does the craft."""
import os
import tempfile

import streamlit as st

os.environ.setdefault("ST_OUT", "/tmp/silent-stickers")

from studio import renderer

st.set_page_config(page_title="Silent", page_icon="🎬", layout="centered")

CSS = """
<style>
  .block-container {max-width: 560px; padding-top: 2.0rem;}
  h1 {letter-spacing: 10px; text-align:center; font-size: 20px; font-weight:500;
      opacity:.85; margin-bottom: 14px}
  #MainMenu, footer, header {visibility: hidden;}
  [data-testid="stVideo"] video {width:100% !important; border-radius:14px; background:#000}
  .hint {font-size:12px; opacity:.55; text-align:center; margin-top:-6px}
</style>
"""


def main():
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown("<h1>S i l e n t</h1>", unsafe_allow_html=True)

    with st.form("make", clear_on_submit=False):
        link = st.text_input("لينك الفيديو", placeholder="https://…")
        up = st.file_uploader("أو ارفع مقطع", type=["mp4", "mov", "m4v", "webm"])
        c1, c2 = st.columns(2)
        start = c1.number_input("من (ثانية)", min_value=0.0, value=0.0, step=0.5)
        end = c2.number_input("لـ (ثانية)", min_value=0.0, value=5.0, step=0.5)
        caption = st.text_input("الكلام", placeholder="اكتب الجملة اللي بتتقال")
        crop = st.number_input("قص من فوق (بكسل، 0 = تلقائي)", min_value=0, max_value=400,
                               value=0, step=10)
        go = st.form_submit_button("اعمل الملصق")

    if not go:
        return

    if not caption.strip():
        st.warning("اكتب الكلام الأول.")
        return
    if end <= start:
        st.warning("آخر المقطع لازم يكون بعد أوله.")
        return

    src = None
    tmp = None
    if up is not None:
        tmp = os.path.join(tempfile.mkdtemp(prefix="up_"), up.name)
        with open(tmp, "wb") as f:
            f.write(up.getbuffer())
        src = tmp
    elif link.strip():
        src = link.strip()
    if not src:
        st.warning("هات لينك أو ارفع مقطع.")
        return

    MSG = {
        "source": "مقدرتش أوصل للفيديو ده. اتأكد إن اللينك بيفتح في المتصفح، أو ارفع الملف.",
        "noaudio": "المقطع ده مفيهوش صوت، والملصق محتاج كلام.",
        "range": "الوقت اللي اخترته مش موجود في الفيديو. جرّب رقم أصغر.",
        "build": "حصلت مشكلة وأنا بجهز الملف. جرّب تاني.",
    }
    try:
        with st.spinner("بشتغل…"):
            item, err = renderer.render(src, start, end, caption, crop=(crop or None))
    except Exception as e:
        # a failure is one Arabic sentence, never a stack trace
        st.error(MSG.get(getattr(e, "code", None), MSG["build"]))
        return
    if not item:
        st.error(MSG["build"])
        return

    st.video(item["file"])
    with open(item["file"], "rb") as f:
        st.download_button("حمّل", f.read(), file_name=item["name"], mime="video/mp4")
    m = item["measurements"]
    st.markdown('<div class="hint">%.1f ثانية · %d كيلوبايت · %d LUFS</div>'
                % (m["duration"], m["size"] // 1024, round(m["lufs"])), unsafe_allow_html=True)


main()
