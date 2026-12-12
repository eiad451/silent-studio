"""Silent Studio — one Arabic chat page. He types, it makes stickers."""
import json
import os
import tempfile
import traceback

import gradio as gr

from studio import brain, deliver, worker

OUT = worker.OUT_DIR

CSS = """
.gradio-container {max-width: 720px !important; margin: auto;}
#title {text-align:center; letter-spacing:6px; font-weight:600; margin-bottom:0}
#sub {text-align:center; opacity:.6; margin-top:2px; font-size:13px}
footer {display:none !important}
"""


def _latest(n=3):
    st = worker.load_state()
    out = []
    for s in st.get("stickers", [])[:n]:
        p = os.path.join(OUT, s["name"])
        if os.path.exists(p):
            out.append((p, s))
    return out


def first_screen():
    hist = []
    items = _latest(3)
    if items:
        hist.append({"role": "assistant", "content": "الشغل الجديد جاهز يا ريس. خد."})
        for p, s in items:
            hist.append({"role": "assistant",
                         "content": gr.Video(value=p, show_download_button=True, height=320)})
    else:
        hist.append({"role": "assistant",
                     "content": "تمام يا ريس. اكتب عايز إيه وأنا أعمل الملصقات."})
    return hist


def _make_block(count, query, history):
    made, errors = worker.make_batch(count=count, query=query)
    if not made:
        history.append({"role": "assistant",
                        "content": "مفيش مشهد نضف دلوقتي. بجرب مصدر تاني وأرجعلك."})
        return history
    for m in made:
        history.append({"role": "assistant",
                        "content": gr.Video(value=m["file"], show_download_button=True, height=320)})
    try:
        deliver.publish_gallery()
    except Exception:
        pass
    line = brain.reply("", made) or "خد يا ريس."
    history.append({"role": "assistant", "content": line})
    return history


def chat(message, history, upload):
    history = history or []
    try:
        if upload:
            history.append({"role": "user", "content": "الفيديو ده"})
            item, err = worker.style_upload(upload)
            if item:
                history.append({"role": "assistant",
                                "content": gr.Video(value=item["file"], show_download_button=True, height=320)})
                history.append({"role": "assistant", "content": "خد يا ريس، نفس الستايل."})
            else:
                history.append({"role": "assistant",
                                "content": "الفيديو ده مش طالع منه حاجة تنفع. ابعت جزء تاني فيه الكلام."})
            return history, "", None

        message = (message or "").strip()
        if not message:
            return history, "", None
        history.append({"role": "user", "content": message})

        req = brain.parse_request(message) or brain.parse_request_fallback(message)
        intent = (req.get("intent") or "make").lower()

        if intent == "status":
            st = worker.load_state()
            n = len(st.get("stickers", []))
            last = st.get("stickers", [{}])[0].get("made_at", "")
            history.append({"role": "assistant",
                            "content": "عندك %d ملصق، آخرهم %s. تحب أعمل كام واحد؟" % (n, last)})
            return history, "", None

        if intent == "ask":
            q = req.get("question") or "تحب أعمل كام ملصق ومن أنهي حاجة؟"
            history.append({"role": "assistant", "content": q})
            return history, "", None

        if intent == "other":
            history.append({"role": "assistant",
                            "content": "ده شغل ملصقات بس يا ريس. قولي عايز ملصقات من إيه."})
            return history, "", None

        count = int(req.get("count") or 3)
        count = max(1, min(count, 8))
        query = req.get("query") or None
        history.append({"role": "assistant", "content": "تمام، شغال."})
        return _make_block(count, query, history), "", None
    except Exception:
        traceback.print_exc()
        history.append({"role": "assistant", "content": "حصلت مشكلة في القص. بجرب تاني."})
        return history, "", None


def build():
    with gr.Blocks(css=CSS, theme=gr.themes.Base(), title="Silent Studio") as demo:
        gr.Markdown("# S i l e n t", elem_id="title")
        gr.Markdown("استوديو الملصقات", elem_id="sub")
        chatbox = gr.Chatbot(type="messages", height=560, rtl=True, show_label=False,
                             avatar_images=(None, None))
        with gr.Row():
            msg = gr.Textbox(placeholder="اكتب هنا… «اعملي 5 ملصقات من مسرح مصر»",
                             show_label=False, lines=1, max_lines=4, scale=5, rtl=True)
            send = gr.Button("ابعت", scale=1, variant="primary")
        with gr.Row():
            up = gr.UploadButton("فيديو من عندك", file_types=["video"], scale=1)
        demo.load(first_screen, outputs=chatbox)
        send.click(chat, [msg, chatbox, up], [chatbox, msg, up])
        msg.submit(chat, [msg, chatbox, up], [chatbox, msg, up])
        up.upload(chat, [msg, chatbox, up], [chatbox, msg, up])
    return demo


if __name__ == "__main__":
    build().queue(default_concurrency_limit=2).launch(
        server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
