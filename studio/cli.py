"""Command line entry point for the scheduled worker."""
import argparse
import json
import os
import sys

from . import deliver, renderer, worker


def main(argv=None):
    ap = argparse.ArgumentParser(prog="silent-studio")
    ap.add_argument("--count", type=int, default=3)
    ap.add_argument("--query", default=None)
    ap.add_argument("--mood", default=None)
    ap.add_argument("--upload", default=None)
    ap.add_argument("--source", default=None)
    ap.add_argument("--start", type=float, default=None)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--caption", default=None)
    ap.add_argument("--no-deliver", action="store_true")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)

    if args.source and args.start is not None and args.end is not None and args.caption:
        try:
            item, err = renderer.render(args.source, args.start, args.end, args.caption)
        except renderer.RenderError as e:
            print(json.dumps({"made": [], "errors": [e.code]}, ensure_ascii=False))
            return 1
        made = [{"file": item["file"], "name": item["name"], "text": item["text"],
                 "source": args.source, "measurements": item["measurements"]}] if item else []
        errors = [err] if err else []
        print(json.dumps({"made": made, "errors": errors, "frames": item["frames"] if item else []},
                         ensure_ascii=False, indent=1))
        return 0 if made else 1
    if args.upload:
        item, err = worker.style_upload(args.upload)
        made = [item] if item else []
        errors = [err] if err else []
    else:
        made, errors = worker.make_batch(count=args.count, query=args.query, mood=args.mood)

    delivered = []
    if not args.no_deliver:
        for m in made:
            d = {}
            drive = deliver.to_drive(m["file"], m["text"])
            if drive is not None:
                d["drive"] = drive
            tg = deliver.to_telegram(m["file"], m["text"])
            if tg is not None:
                d["telegram"] = tg
            delivered.append(d)
    # No public gallery: the library lives only in his own Drive.

    summary = {
        "made": [{"name": m["name"], "text": m["text"], "source": m["source"],
                  "measurements": m["measurements"]} for m in made],
        "errors": errors,
        "delivered": delivered,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=1)
    return 0 if made else 1


if __name__ == "__main__":
    raise SystemExit(main())
