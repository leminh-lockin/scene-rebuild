"""Fill in the form from a picture: python -m city.read l1|l2|f PICTURE OUT.yaml [PICTURE OUT.yaml ...]"""
import base64
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from PIL import Image

from city import form as F

LOCAL = {"l1": "qwen3.5:9b", "l2": "qwen3.6:35b-a3b-q4_K_M"}
PROMPT = (Path(__file__).parent / "read.md").read_text()
TRIES = 3


def tidy(form):
    """Order pairs that a reader gave the wrong way round; nothing else is changed."""
    for kind in ("landmarks", "near", "signs"):
        for item in form.get(kind) or []:
            b = item.get("box")
            if b and len(b) == 4:
                item["box"] = [min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])]
    for item in form.get("districts") or []:
        for key in ("x", "d", "tops"):
            if key in item:
                item[key] = sorted(item[key])
    return form


def ask_local(name, image, text):
    im = Image.open(image).convert("RGB")
    im.thumbnail((1280, 1280))
    buffer = io.BytesIO()
    im.save(buffer, "PNG")
    body = {"model": LOCAL[name], "stream": False, "think": False, "keep_alive": "2m", "format": F.json_schema(),
            "options": {"temperature": 0, "presence_penalty": 0, "num_ctx": 12288, "num_predict": 4500, "seed": 1},
            "messages": [{"role": "user", "content": text, "images": [base64.b64encode(buffer.getvalue()).decode()]}]}
    request = urllib.request.Request("http://127.0.0.1:11434/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(request, timeout=900))
    return r["message"]["content"], {"in": r.get("prompt_eval_count", 0), "out": r["eval_count"], "paid": 0}


def ask_frontier(name, image, text):
    desk = Path(tempfile.mkdtemp(prefix="city-read-"))   # a folder with the picture and nothing else
    Image.open(image).convert("RGB").save(desk / "picture.png")
    text += f"\n\nThe picture is {desk}/picture.png (open it with Read). The JSON must follow this schema:\n{json.dumps(F.json_schema())}"
    run = subprocess.run(["claude", "-p", "--model", "opus", "--effort", "medium", "--setting-sources", "", "--strict-mcp-config",
                          "--tools", "Read", "--output-format", "json"], input=text, capture_output=True, text=True, timeout=900, cwd=desk)
    shutil.rmtree(desk)
    r = json.loads(run.stdout)
    u = r["usage"]
    paid = u["input_tokens"] + u.get("cache_creation_input_tokens", 0) + u.get("cache_read_input_tokens", 0)
    return r["result"], {"in": paid, "out": u["output_tokens"], "paid": paid + u["output_tokens"]}


def read(name, image, out):
    ask, text, cost, start, best = ask_local if name in LOCAL else ask_frontier, PROMPT, [], time.time(), None
    for _ in range(TRIES):
        answer, used = ask(name, image, text)
        cost.append(used)
        try:
            form = tidy(json.loads(re.search(r"\{.*\}", answer, re.S).group()))
            errors = F.check(F.defaults(form))
            if best is None or len(errors) < len(best[1]):
                best = form, errors
        except (ValueError, AttributeError, KeyError, TypeError) as error:
            errors = [f"the answer is not valid JSON ({str(error)[:80]}); keep the lists shorter"]
        if not errors:
            break
        text = PROMPT + "\n\nYour last form had these errors. Give the whole form again without them:\n" + "\n".join(errors[:12])
    form, errors = best or ({}, ["no valid answer"])
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    F.save(F.defaults(form), out)
    info = {"reader": name, "seconds": round(time.time() - start, 1), "calls": cost, "errors": errors}
    out.with_suffix(".cost.json").write_text(json.dumps(info))
    print(out, json.dumps(info), flush=True)


if __name__ == "__main__":
    pairs = sys.argv[2:]
    for image, target in zip(pairs[::2], pairs[1::2]):
        if not Path(target).exists():
            read(sys.argv[1], image, target)
