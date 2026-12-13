"""Silent Studio - he picks the moment, the page hears the line and writes it."""
import os
import tempfile

import streamlit as st

os.environ.setdefault("ST_OUT", "/tmp/silent-stickers")

# A free key kept in the app's settings (Settings -> Secrets) reaches the code
# that uses it, the same way the worker gets it from GitHub Actions secrets.
try:
    for _k, _v in dict(st.secrets).items():
        if isinstance(_v, str):
            os.environ.setdefault(_k, _v)
except Exception:
    pass

from studio import renderer, speech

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

MSG = {
    "source": "مقدرتش أوصل للفيديو ده. اتأكد إن اللينك بيفتح في المتصفح، أو ارفع الملف.",
    "noaudio": "المقطع ده مفيهوش صوت، والملصق محتاج كلام.",
    "range": "الوقت اللي اخترته مش موجود في الفيديو. جرّب رقم أصغر.",
    "build": "حصلت مشكلة وأنا بجهز الملف. جرّب تاني.",
}


def source_path(link, up):
    """The clip to work on: a saved upload, or the link as he gave it."""
    if up is not None:
        key = "src|%s|%d" % (up.name, getattr(up, "size", 0))
        path = st.session_state.get(key)
        if path and os.path.exists(path):
            return path
        tmp = os.path.join(tempfile.mkdtemp(prefix="up_"), up.name)
        with open(tmp, "wb") as f:
            f.write(up.getbuffer())
        st.session_state[key] = tmp
        return tmp
    return (link or "").strip() or None


def caption_field(src, start, end):
    """The line, heard and written by the page. He can still fix it."""
    if not src:
        st.text_input("الكلام", placeholder="بيتكتب لوحده من صوت المقطع")
        return ""
    key = "cap|%s|%.1f|%.1f" % (src, float(start), float(end))
    if key not in st.session_state:
        heard = ""
        try:
            with st.spinner("بسمع الكلام من المقطع… أول مرة بجهّز الموديل، خد دقيقة."):
                heard = speech.listen(src, start, end)
        except Exception:
            heard = ""
        st.session_state[key] = heard
        st.session_state[key + "|heard"] = bool(heard)
    st.text_input("الكلام", key=key, placeholder="بيتكتب لوحده من صوت المقطع")
    if st.session_state.get(key + "|heard"):
        st.markdown('<div class="hint">الكلام اتكتب لوحده من الصوت. عدّل أي كلمة غلط قبل ما تعمل الملصق.</div>',
                    unsafe_allow_html=True)
    elif not st.session_state.get(key):
        st.markdown('<div class="hint">مقدرتش أسمع كلام واضح في الجزء ده. اكتبه بنفسك.</div>',
                    unsafe_allow_html=True)
    return st.session_state.get(key, "") or ""


def main():
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown("<h1>S i l e n t</h1>", unsafe_allow_html=True)

    link = st.text_input("لينك الفيديو", placeholder="https://…")
    up = st.file_uploader("أو ارفع مقطع", type=["mp4", "mov", "m4v", "webm"])
    c1, c2 = st.columns(2)
    start = c1.number_input("من (ثانية)", min_value=0.0, value=0.0, step=0.5)
    end = c2.number_input("لـ (ثانية)", min_value=0.0, value=5.0, step=0.5)

    src = source_path(link, up)
    caption = caption_field(src, start, end)
    crop = st.number_input("قص من فوق (بكسل، 0 = تلقائي)", min_value=0, max_value=400,
                           value=0, step=10)

    go = st.button("اعمل الملصق", type="primary")
    if not go:
        return

    if not caption.strip():
        st.warning("مفيش كلام. اكتب الجملة في خانة الكلام الأول.")
        return
    if end <= start:
        st.warning("آخر المقطع لازم يكون بعد أوله.")
        return
    if not src:
        st.warning("هات لينك أو ارفع مقطع.")
        return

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
