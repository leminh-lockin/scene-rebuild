"""Blind A/B voting page for scene comparisons.

    python -m production.vote pairs.json -o vote.html
    python -m production.vote --score votes.json key.json

`pairs.json` is a list of pairs, each:
    {"id": "...", "original": "path/photo.jpg",
     "old": "path/a.png", "new": "path/b.png", "seed": 123}

The generated HTML is one self-contained local file: every image is inlined as
a data URI, so it opens from disk with no network. Pairs appear in a random
order and the two candidates are shuffled left/right by a per-pair seed, so the
readable page never reveals which side is the old render and which is the new
one. The mapping from (pair, side) to old/new is written to a separate
`key.json` next to the HTML and is the only place that holds the answer.

Two questions per pair are asked in Vietnamese; answers are left / right /
equal, selectable by click or keyboard. A button saves `votes.json`.
"""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import random
import sys
from pathlib import Path

Q_PREFER = "Bạn thích có cảnh nào hơn?"
Q_LIKENESS = "Cảnh nào giống ảnh gốc hơn?"
QUESTIONS = [("prefer", Q_PREFER), ("likeness", Q_LIKENESS)]


def _data_uri(path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    mime = mime or "application/octet-stream"
    raw = path.read_bytes()
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def build(pairs_path: Path, out_html: Path) -> Path:
    pairs = json.loads(pairs_path.read_text())
    base = pairs_path.resolve().parent

    def resolve(p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else (base / q)

    # Global presentation order (seeded by the first pair's seed, or 0).
    order_seed = pairs[0].get("seed", 0) if pairs else 0
    order = list(range(len(pairs)))
    random.Random(order_seed).shuffle(order)

    display = []   # what the page sees (no old/new labels)
    key = []       # the secret mapping, written to key.json only
    for display_index, src_index in enumerate(order):
        pair = pairs[src_index]
        seed = int(pair.get("seed", src_index))
        # Decide which candidate goes left vs right, deterministically from the seed.
        swap = random.Random(seed).random() < 0.5
        left_role, right_role = ("new", "old") if swap else ("old", "new")
        left_src = resolve(pair[left_role])
        right_src = resolve(pair[right_role])

        display.append({
            "index": display_index,
            "id": pair.get("id", f"pair{src_index}"),
            "original": _data_uri(resolve(pair["original"])),
            "left": _data_uri(left_src),
            "right": _data_uri(right_src),
        })
        key.append({
            "index": display_index,
            "id": pair.get("id", f"pair{src_index}"),
            "left": left_role,
            "right": right_role,
        })

    html = _render(display)
    out_html = out_html.resolve()
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    key_path = out_html.with_name("key.json")
    key_path.write_text(json.dumps(key, indent=2))
    return out_html


def _render(display: list[dict]) -> str:
    # Pair data carries no old/new information; only left/right image data.
    payload = json.dumps([
        {"index": d["index"], "id": d["id"], "original": d["original"],
         "left": d["left"], "right": d["right"]}
        for d in display
    ])
    questions = json.dumps(QUESTIONS, ensure_ascii=False)
    return _HTML_TEMPLATE.replace("__PAIRS__", payload).replace("__QUESTIONS__", questions)


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<title>So sánh cảnh</title>
<style>
  body { font-family: sans-serif; margin: 0; background: #111; color: #eee; }
  header { padding: 8px 16px; background: #000; position: sticky; top: 0; }
  #progress { font-size: 14px; color: #aaa; }
  main { max-width: 1100px; margin: 0 auto; padding: 16px; }
  .orig { text-align: center; margin-bottom: 12px; }
  .orig img { max-height: 240px; max-width: 100%; border: 2px solid #444; }
  .orig .cap { font-size: 13px; color: #aaa; }
  .candidates { display: flex; gap: 16px; justify-content: center; }
  .cand { flex: 1; text-align: center; }
  .cand img { max-width: 100%; max-height: 360px; border: 3px solid #333; }
  .question { margin: 16px 0; }
  .question .q { font-weight: bold; margin-bottom: 6px; }
  .opts button { margin: 4px; padding: 8px 16px; font-size: 15px; cursor: pointer;
                 background: #222; color: #eee; border: 1px solid #555; border-radius: 6px; }
  .opts button.sel { background: #2a6; color: #000; border-color: #2a6; }
  nav { display: flex; gap: 8px; justify-content: center; margin: 20px 0; }
  nav button { padding: 8px 16px; font-size: 15px; cursor: pointer; }
  #save { background: #46c; color: #fff; border: none; border-radius: 6px; }
  .hint { font-size: 12px; color: #888; text-align: center; }
</style>
</head>
<body>
<header>
  <span id="progress"></span>
  &nbsp; <button id="save">Lưu votes.json</button>
</header>
<main>
  <div class="orig">
    <div class="cap">Ảnh gốc</div>
    <img id="original" alt="original">
  </div>
  <div class="candidates">
    <div class="cand"><div class="cap">Trái (phím 1)</div><img id="imgLeft" alt="left"></div>
    <div class="cand"><div class="cap">Phải (phím 2)</div><img id="imgRight" alt="right"></div>
  </div>
  <div id="questions"></div>
  <nav>
    <button id="prev">← Trước (P)</button>
    <button id="next">Sau (N) →</button>
  </nav>
  <div class="hint">Phím tắt: trả lời "trái" = Q/A, "phải" = W/S, "bằng nhau" = E/D cho hai câu hỏi.
  Dùng ← → hoặc P/N để chuyển cặp.</div>
</main>
<script>
const PAIRS = __PAIRS__;
const QUESTIONS = __QUESTIONS__;
const ANSWERS = [
  {v: "left", label: "Trái"},
  {v: "right", label: "Phải"},
  {v: "equal", label: "Bằng nhau"},
];
let cur = 0;
const votes = {}; // index -> {id, prefer, likeness}

function ensure(i) {
  if (!votes[i]) votes[i] = {id: PAIRS[i].id};
  return votes[i];
}

function renderQuestions() {
  const host = document.getElementById("questions");
  host.innerHTML = "";
  QUESTIONS.forEach(([key, text]) => {
    const wrap = document.createElement("div");
    wrap.className = "question";
    const q = document.createElement("div");
    q.className = "q";
    q.textContent = text;
    wrap.appendChild(q);
    const opts = document.createElement("div");
    opts.className = "opts";
    ANSWERS.forEach(a => {
      const b = document.createElement("button");
      b.textContent = a.label;
      b.dataset.key = key;
      b.dataset.val = a.v;
      if (ensure(cur)[key] === a.v) b.classList.add("sel");
      b.onclick = () => choose(key, a.v);
      opts.appendChild(b);
    });
    wrap.appendChild(opts);
    host.appendChild(wrap);
  });
}

function choose(key, val) {
  ensure(cur)[key] = val;
  renderQuestions();
  updateProgress();
}

function updateProgress() {
  let done = 0;
  for (let i = 0; i < PAIRS.length; i++) {
    const v = votes[i];
    if (v && v.prefer && v.likeness) done++;
  }
  document.getElementById("progress").textContent =
    `Cặp ${cur + 1}/${PAIRS.length} · đã trả lời đủ ${done}/${PAIRS.length}`;
}

function show() {
  const p = PAIRS[cur];
  document.getElementById("original").src = p.original;
  document.getElementById("imgLeft").src = p.left;
  document.getElementById("imgRight").src = p.right;
  ensure(cur);
  renderQuestions();
  updateProgress();
}

function go(delta) {
  cur = Math.max(0, Math.min(PAIRS.length - 1, cur + delta));
  show();
}

document.getElementById("prev").onclick = () => go(-1);
document.getElementById("next").onclick = () => go(1);
document.getElementById("save").onclick = () => {
  const out = [];
  for (let i = 0; i < PAIRS.length; i++) {
    const v = votes[i] || {id: PAIRS[i].id};
    out.push({index: i, id: PAIRS[i].id,
              prefer: v.prefer || null, likeness: v.likeness || null});
  }
  const blob = new Blob([JSON.stringify(out, null, 2)], {type: "application/json"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "votes.json";
  a.click();
};

document.addEventListener("keydown", e => {
  const k = e.key.toLowerCase();
  if (k === "n" || k === "arrowright") { go(1); return; }
  if (k === "p" || k === "arrowleft") { go(-1); return; }
  // question 1 (prefer): q/w/e ; question 2 (likeness): a/s/d
  const map = {q:["prefer","left"], w:["prefer","right"], e:["prefer","equal"],
               a:["likeness","left"], s:["likeness","right"], d:["likeness","equal"]};
  if (map[k]) { choose(map[k][0], map[k][1]); }
});

show();
</script>
</body>
</html>
"""


def score(votes_path: Path, key_path: Path) -> dict:
    votes = json.loads(votes_path.read_text())
    key = json.loads(key_path.read_text())
    key_by_index = {k["index"]: k for k in key}

    # counts[question][role] where role in {"old","new","equal"}
    counts = {q: {"old": 0, "new": 0, "equal": 0, "missing": 0} for q, _ in QUESTIONS}
    for v in votes:
        idx = v["index"]
        mapping = key_by_index.get(idx)
        if mapping is None:
            continue
        for q, _ in QUESTIONS:
            ans = v.get(q)
            if ans is None:
                counts[q]["missing"] += 1
            elif ans == "equal":
                counts[q]["equal"] += 1
            elif ans in ("left", "right"):
                counts[q][mapping[ans]] += 1
    return counts


def print_score(counts: dict) -> None:
    labels = {"prefer": Q_PREFER, "likeness": Q_LIKENESS}
    for q, _ in QUESTIONS:
        c = counts[q]
        print(f"{labels[q]}")
        print(f"  new:   {c['new']}")
        print(f"  old:   {c['old']}")
        print(f"  equal: {c['equal']}")
        print(f"  missing: {c['missing']}")


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--score":
        if len(argv) < 3:
            print("usage: production.vote --score votes.json key.json", file=sys.stderr)
            return 2
        counts = score(Path(argv[1]), Path(argv[2]))
        print_score(counts)
        return 0

    parser = argparse.ArgumentParser(prog="production.vote")
    parser.add_argument("pairs", type=Path)
    parser.add_argument("-o", "--out", required=True, type=Path)
    ns = parser.parse_args(argv)
    out = build(ns.pairs, ns.out)
    print(f"wrote {out}")
    print(f"wrote {out.with_name('key.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
