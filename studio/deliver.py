"""Delivery: Google Drive, Telegram, and the gallery the phone page reads.

Every channel is optional. A missing secret disables that channel; nothing here
can stop a sticker from being made.
"""
import json
import mimetypes
import os
import urllib.parse
import urllib.request
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def _post_multipart(url, fields, file_path, field_name="file", timeout=120):
    boundary = "----silent" + uuid.uuid4().hex
    body = bytearray()
    for k, v in fields.items():
        body += ("--%s\r\nContent-Disposition: form-data; name=\"%s\"\r\n\r\n%s\r\n"
                 % (boundary, k, v)).encode()
    fname = os.path.basename(file_path)
    ctype = mimetypes.guess_type(fname)[0] or "application/octet-stream"
    body += ("--%s\r\nContent-Disposition: form-data; name=\"%s\"; filename=\"%s\"\r\n"
             "Content-Type: %s\r\n\r\n" % (boundary, field_name, fname, ctype)).encode()
    with open(file_path, "rb") as f:
        body += f.read()
    body += ("\r\n--%s--\r\n" % boundary).encode()
    req = urllib.request.Request(url, data=bytes(body), method="POST",
                                 headers={"Content-Type": "multipart/form-data; boundary=%s" % boundary})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def to_drive(file_path, caption="", timeout=120):
    """Upload through the Apps Script web app on his own Google account."""
    url = os.environ.get("DRIVE_WEBHOOK")
    token = os.environ.get("DRIVE_WEBHOOK_TOKEN", "")
    if not url:
        return None
    try:
        out = _post_multipart(url, {"token": token, "caption": caption}, file_path, timeout=timeout)
        return {"ok": True, "response": out[:400]}
    except Exception as e:
        return {"ok": False, "error": str(e)[:300]}


def to_telegram(file_path, caption="", timeout=120):
    token = os.environ.get("TG_BOT_TOKEN")
    chat = os.environ.get("TG_CHAT_ID")
    if not token or not chat:
        return None
    try:
        out = _post_multipart(
            "https://api.telegram.org/bot%s/sendVideo" % token,
            {"chat_id": chat, "caption": caption[:900], "supports_streaming": "true"},
            file_path, field_name="video", timeout=timeout)
        d = json.loads(out)
        return {"ok": bool(d.get("ok")), "response": d.get("description", "")}
    except Exception as e:
        return {"ok": False, "error": str(e)[:300]}


def publish_gallery(state_path=None, docs_dir=None):
    """Write the manifest + copy the stickers the phone page shows."""
    import shutil
    state_path = state_path or os.environ.get("ST_STATE", os.path.join(ROOT, "state", "state.json"))
    docs_dir = docs_dir or os.path.join(ROOT, "docs")
    try:
        with open(state_path, encoding="utf-8") as f:
            st = json.load(f)
    except Exception:
        return None
    stickers = st.get("stickers", [])[:24]
    os.makedirs(os.path.join(docs_dir, "stickers"), exist_ok=True)
    keep = set()
    items = []
    for s in stickers:
        src = os.path.join(ROOT, "stickers", s["name"])
        if not os.path.exists(src):
            continue
        keep.add(s["name"])
        dst = os.path.join(docs_dir, "stickers", s["name"])
        if not os.path.exists(dst):
            shutil.copyfile(src, dst)
        items.append(s)
    for fn in os.listdir(os.path.join(docs_dir, "stickers")):
        if fn not in keep and fn.endswith(".mp4"):
            try:
                os.remove(os.path.join(docs_dir, "stickers", fn))
            except OSError:
                pass
    manifest = {"updated": items[0]["made_at"] if items else None, "count": len(items), "items": items}
    with open(os.path.join(docs_dir, "gallery.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    return manifest
