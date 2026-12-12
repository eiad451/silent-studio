"""Delivery: Google Drive, Telegram, and the gallery the phone page reads.

Every channel is optional. A missing secret disables that channel; nothing here
can stop a sticker from being made.
"""
import base64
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


def to_drive(file_path, caption="", timeout=180):
    """Upload through the Apps Script web app on his own Google account.

    Apps Script never exposes file parts (a multipart upload arrives with only
    the text fields), so the bytes travel as base64 in a form field.
    """
    url = os.environ.get("DRIVE_WEBHOOK")
    token = os.environ.get("DRIVE_WEBHOOK_TOKEN", "")
    if not url:
        return None
    try:
        with open(file_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        fields = {"token": token, "name": os.path.basename(file_path), "b64": b64}
        if caption:
            fields["caption"] = caption[:900]
        req = urllib.request.Request(
            url, data=urllib.parse.urlencode(fields).encode(), method="POST",
            headers={"Content-Type": "application/x-www-form-urlencoded"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            txt = r.read().decode("utf-8", "replace")
        try:
            d = json.loads(txt)
        except Exception:
            return {"ok": False, "error": txt[:200]}
        return {"ok": bool(d.get("ok")), "id": d.get("id"), "url": d.get("url"),
                "why": d.get("why") or d.get("msg")}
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


# --------------------------------------------------------- keep the gallery

GH_API = "https://api.github.com/repos/%s/contents/%s"


def _gh_put(repo, path, data_bytes, token, message):
    import base64
    url = GH_API % (repo, path)
    req = urllib.request.Request(url, headers={
        "Authorization": "token " + token, "Accept": "application/vnd.github+json",
        "User-Agent": "silent-studio"})
    sha = None
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            sha = json.loads(r.read().decode()).get("sha")
    except Exception:
        sha = None
    body = {"message": message, "content": base64.b64encode(data_bytes).decode()}
    if sha:
        body["sha"] = sha
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="PUT", headers={
        "Authorization": "token " + token, "Accept": "application/vnd.github+json",
        "Content-Type": "application/json", "User-Agent": "silent-studio"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


def publish_to_repo(item, repo=None, token=None):
    """Put the sticker in docs/stickers and prepend it to the gallery manifest."""
    repo = repo or os.environ.get("ST_GALLERY_REPO", "eiad451/silent-studio")
    token = token or os.environ.get("GITHUB_TOKEN")
    if not token:
        return None
    name = item["name"]
    try:
        with open(item["file"], "rb") as f:
            _gh_put(repo, "docs/stickers/" + name, f.read(), token, "sticker " + name)
        raw = "https://raw.githubusercontent.com/%s/main/docs/gallery.json" % repo
        try:
            with urllib.request.urlopen(raw, timeout=20) as r:
                gal = json.loads(r.read().decode())
        except Exception:
            gal = {"items": []}
        entry = {"name": name, "text": item.get("text", ""), "source": item.get("source", ""),
                 "made_at": item.get("made_at", ""), "measurements": item.get("measurements", {})}
        gal["items"] = [entry] + [x for x in gal.get("items", []) if x.get("name") != name]
        gal["items"] = gal["items"][:40]
        gal["count"] = len(gal["items"])
        gal["updated"] = entry["made_at"]
        _gh_put(repo, "docs/gallery.json", json.dumps(gal, ensure_ascii=False, indent=1).encode(),
                token, "gallery " + name)
        return "https://raw.githubusercontent.com/%s/main/docs/stickers/%s" % (repo, name)
    except Exception as e:
        return {"error": str(e)[:200]}
