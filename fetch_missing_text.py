"""
Fill in Acts that have no text in legislation.jsonl.

legislation.gov.uk offers some older Acts only as PDFs of the printed page. This script:
  1. download: saves those PDFs, one request every 5 seconds as the site's robots.txt asks
  2. ocr:      reads each page with Tesseract
  3. merge:    writes a new JSONL file with the text added

Needs poppler-utils and tesseract-ocr (Ubuntu: apt install poppler-utils tesseract-ocr;
Mac: brew install poppler tesseract). Each step skips work that is already done.

  python fetch_missing_text.py download
  python fetch_missing_text.py ocr
  python fetch_missing_text.py merge --out legislation_full.jsonl
"""

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
MIN_TEXT_CHARS = 1000  # shorter records hold only a title, a URL and a date
DELAY = 5
USER_AGENT = "legislation-text-fetcher/1.0 (small one-off download, 5 s between requests)"


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def missing(records):
    return [r for r in records if len(r["text"]) < MIN_TEXT_CHARS]


def key(record) -> str:
    """File name for a record, e.g. "ukla_Geo5_7-8_53"."""
    return record["id"].split("legislation.gov.uk/")[1].replace("/", "_")


_last_request = 0.0


def get(url: str) -> bytes:
    global _last_request
    time.sleep(max(0.0, _last_request + DELAY - time.time()))
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=120) as r:
            return r.read()
    finally:
        _last_request = time.time()


def guess_pdf_url(record) -> str:
    kind, *_, number = record["id"].split("legislation.gov.uk/")[1].split("/")
    year = re.match(r"\d{4}", record["year_number"]).group(0)
    return f"{record['id']}/pdfs/{kind}_{year}{int(number):04d}_en.pdf"


def download(records, folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    todo = [r for r in missing(records) if not (folder / f"{key(r)}.pdf").exists()]
    for n, r in enumerate(todo, 1):
        data, error = b"", ""
        try:
            data = get(guess_pdf_url(r))
        except (urllib.error.URLError, TimeoutError, ValueError) as e:
            error = str(e)
        if not data.startswith(b"%PDF"):
            # The guess was wrong, so ask the site's metadata for the real address.
            try:
                xml = get(r["source_xml_url"]).decode("utf-8", "replace")
                links = re.findall(r'URI="([^"]+\.pdf)"', xml)
                data = get(links[0].replace("http://", "https://")) if links else b""
                error = "" if links else "no PDF listed"
            except (urllib.error.URLError, TimeoutError) as e:
                error = str(e)
        if data.startswith(b"%PDF"):
            (folder / f"{key(r)}.pdf").write_bytes(data)
            print(f"{n}/{len(todo)} {r['title']} ({len(data) // 1024} KB)", flush=True)
        else:
            print(f"{n}/{len(todo)} FAILED {r['title']}: {error or 'not a PDF'}", flush=True)


# ---------------------------------------------------------------------------
# OCR
# ---------------------------------------------------------------------------

_SECTION = re.compile(r"^[^\w(]{0,2}(\d{1,3}[A-Z]?)\s?[.,]\s*[-—–_~]*\s*(?=[(A-Z“\"'])")
_RUNNING_HEAD = re.compile(r"^\W*(?:\[?\d{0,4}\W*)?(?:c|ch|chap|cap)\s?[.,]|\bAct\W+\d{4}\W*(?:\w{1,3}\W*)?$|^\W*\w{1,5}\W*$|\[Ch\.|(?:Edw|Geo|Vict|Eliz)\w*\.?\W*[\dIV]*\W*\]?$", re.I)


def tesseract(image: Path, *options: str) -> str:
    env = {**os.environ, "OMP_THREAD_LIMIT": "1"}
    return subprocess.run(["tesseract", str(image), "-", *options], capture_output=True, text=True, env=env).stdout


def ocr_words(image: Path) -> tuple[list[tuple], float]:
    """((line key, left, top, right, bottom, word) for each word, how sure Tesseract is on average from 0 to 100)."""
    words, sure = [], []
    for row in tesseract(image, "tsv").splitlines()[1:]:
        f = row.split("\t")
        # Keep doubtful words, drop doubtful specks.
        if len(f) == 12 and f[0] == "5" and f[11].strip() and (re.search(r"\w", f[11]) or float(f[10]) >= 50):
            x, y, w, h = map(int, f[6:10])
            words.append((tuple(map(int, f[2:5])), x, y, x + w, y + h, f[11].strip()))
            sure.append(float(f[10]))
    return words, sum(sure) / len(sure) if sure else 0.0


def rotate(image: Path, quarter_turns: int) -> Path:
    """Turn a PGM image clockwise."""
    raw = image.read_bytes()
    header = re.match(rb"P5\s+(\d+)\s+(\d+)\s+255\s", raw)
    w, h, data = int(header[1]), int(header[2]), raw[header.end():]
    for _ in range(quarter_turns):
        data = b"".join(data[(h - 1) * w + x :: -w] if x or h > 1 else data for x in range(w))
        w, h = h, w
    out = image.with_name(f"r{quarter_turns}-{image.name}")
    out.write_bytes(b"P5\n%d %d\n255\n" % (w, h) + data)
    return out


def read_page(image: Path) -> list[tuple]:
    """The words on a page. A page that reads badly is tried sideways, and given up if that doesn't help."""
    words, sure = ocr_words(image)
    if len(words) > 20 and sure < 75:
        for turns in (1, 3):
            turned = rotate(image, turns)
            words2, sure2 = ocr_words(turned)
            turned.unlink()
            if len(words2) > 20 and sure2 > sure + 10:
                words, sure = words2, sure2
    return words if sure >= 50 else []


def body_column(words) -> tuple[int, int]:
    """Left and right edges of the main text. Side notes sit outside them, across a strip with little ink."""
    step = 10
    bins = [0] * (max(w[3] for w in words) // step + 2)
    for _, x0, _, x1, _, _ in words:
        for b in range(x0 // step, x1 // step + 1):
            bins[b] += 1
    need = 0.35 * sorted(bins)[int(len(bins) * 0.8)]
    best, start = (0, len(bins)), None
    runs = []
    for b, n in enumerate(bins + [0]):
        if n > need and start is None:
            start = b
        elif n <= need and start is not None:
            runs.append((start, b))
            start = None
    if runs:
        best = max(runs, key=lambda r: r[1] - r[0])
    # Without a clearly dominant column (tables, title pages), keep the whole width.
    if best[1] - best[0] < 0.45 * len(bins):
        return 0, len(bins) * step
    return best[0] * step - step, best[1] * step + step


def _shape(word: str) -> tuple[bool, bool]:
    """Whether a word has tall letters and letters that hang below the line; only words alike compare in height."""
    return bool(re.search(r"[bdfhklA-Z0-9]", word)), bool(re.search(r"[gpqyj,;]", word))


def split_side_notes(words) -> tuple[list, list]:
    """The words of the main text, and the words of the side notes.

    The column edges are only a first guess. Side notes are separated from the main text by a gap and
    printed smaller, so a word next to the main text that has neither belongs to the main text.
    """
    left, right = body_column(words)
    lines: dict[tuple, list] = {}
    for w in words:
        lines.setdefault(w[0], []).append(w)
    heights: dict[tuple, list] = {}
    for w in words:
        if left <= (w[1] + w[3]) / 2 <= right:
            heights.setdefault(_shape(w[5]), []).append(w[4] - w[2])

    def body_size(run) -> bool:
        ratios = []
        for w in run:
            same = sorted(heights.get(_shape(w[5]), []))
            if len(same) >= 5:
                ratios.append((w[4] - w[2]) / same[len(same) // 2])
        return not ratios or 0.91 <= sorted(ratios)[len(ratios) // 2] <= 1.25

    inside, outside = [], []
    for line in lines.values():
        line.sort(key=lambda w: w[1])
        body = [i for i, w in enumerate(line) if left <= (w[1] + w[3]) / 2 <= right or w[1] < left < w[3] - 40]
        if not body:
            outside += line
            continue
        first, last = body[0], body[-1]
        spaces = sorted(max(0, b[1] - a[3]) for a, b in zip(line[first:last], line[first + 1 : last + 1]))
        normal = min(max(spaces[len(spaces) // 2] if spaces else 0, 14), 30) * 1.6
        while first > 0 and line[first][1] - line[first - 1][3] <= normal:
            first -= 1
        while last < len(line) - 1 and line[last + 1][1] - line[last][3] <= normal:
            last += 1
        if not body_size(line[first : body[0]]):
            first = body[0]
        if not body_size(line[body[-1] + 1 : last + 1]):
            last = body[-1]
        if first > 0 and re.fullmatch(r"\W*\w{1,4}[).]\W*", line[first - 1][5]) and not re.search(r"\d{4}|^c", line[first - 1][5]):
            first -= 1  # a number such as "(2)" or "14." in front of the text
        inside += line[first : last + 1]
        outside += line[:first] + line[last + 1 :]
    return inside, outside


def group_lines(words) -> list[tuple[int, int, str]]:
    """Words joined into lines from top to bottom, as (top, bottom, text).

    Tesseract already says which words share a line. It can cut one printed line into pieces,
    so pieces at the same height that sit side by side are joined again.
    """
    pieces: dict[tuple, list] = {}
    for w in words:
        pieces.setdefault(w[0], []).append(w)
    rows: list[list] = []
    for piece in sorted(pieces.values(), key=_middle):
        height = sorted(w[4] - w[2] for w in piece)[len(piece) // 2]
        for row in rows[-3:]:
            apart = all(p[3] <= w[1] or w[3] <= p[1] for p in row for w in piece)
            if apart and abs(_middle(row) - _middle(piece)) < 0.5 * height:
                row.extend(piece)
                break
        else:
            rows.append(list(piece))
    return [
        (min(w[2] for w in r), max(w[4] for w in r), " ".join(w[5] for w in sorted(r, key=lambda w: w[1])))
        for r in rows
    ]


def _middle(words) -> float:
    mids = sorted((w[2] + w[4]) / 2 for w in words)
    return mids[len(mids) // 2]


def page_lines(image: Path) -> list[str]:
    words = read_page(image)
    if not words:
        return []
    inside, outside = split_side_notes(words)
    body = group_lines(inside)
    # Running heads and page numbers: only looked for in the first and last lines of the page.
    while body and _RUNNING_HEAD.search(body[0][2]) and len(body[0][2]) < 90:
        body.pop(0)
    while body and re.fullmatch(r"\W*\w{0,4}\W*", body[-1][2]):
        body.pop()

    # Side notes: lines close together form one note.
    notes: list[list] = []
    for top, bottom, text in group_lines(outside):
        if notes and top - notes[-1][1] < 40:
            notes[-1][1], notes[-1][2] = bottom, f"{notes[-1][2]}\n{text}"
        else:
            notes.append([top, bottom, text])

    out = []
    for top, bottom, text in body:
        m = _SECTION.match(text)
        if m:
            near = [n for n in notes if abs(n[0] - top) < 70 and re.search(r"[A-Za-z]{4}", n[2])]
            heading = join_lines(near[0][2].split("\n")).rstrip(" .,") + " " if near else ""
            text = f"{heading}{m.group(1)} {text[m.end():]}"
        out.append(text)
    return out


def join_lines(lines: list[str]) -> str:
    text = "\n".join(lines)
    text = re.sub(r"(\w)[-¬­]\n(?=[a-z])", r"\1", text)  # words split across lines
    return re.sub(r"\s+", " ", text).strip()


def ocr_pdf(pdf: Path, pool: ThreadPoolExecutor) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdftoppm", "-gray", "-scale-to", "3200", str(pdf), f"{tmp}/p"], stderr=subprocess.DEVNULL, check=False)
        pages = list(pool.map(page_lines, sorted(Path(tmp).glob("p-*.pgm"))))
    return join_lines([line for page in pages for line in page])


def only_this_act(text: str, title: str) -> str:
    """Public Acts were printed one after another, so a PDF can hold the end of one Act and the start of the next."""
    starts = [m.start() for m in re.finditer(r"\bCHAPTER\W+\w{1,8}\W+An Act\b", text)]
    if len(starts) < 2 and not (starts and starts[0] > 1500):
        return text
    want = set(re.findall(r"[a-z]{4,}|\d{4}", title.lower()))

    def score(part: str) -> float:
        cited = " ".join(re.findall(r"(?:cited|known)\b.{0,40}?\bas\b(.{0,160})", part)).lower()
        return len(want & set(re.findall(r"[a-z]{4,}|\d{4}", cited))) / max(1, len(want))

    edges = ([0] if starts[0] > 1500 else []) + starts + [len(text)]
    parts = [text[a:b] for a, b in zip(edges, edges[1:])]
    best = max(parts, key=lambda p: (score(p), len(p)))
    return best.strip() if score(best) >= 0.5 else text


def ocr(records, folder: Path, workers: int):
    titles = {f"{key(r)}.pdf": r["title"] for r in missing(records)}
    pdfs = [p for name in titles if (p := folder / name).exists() and not p.with_suffix(".txt").exists()]
    pdfs.sort(key=lambda p: p.stat().st_size)
    with ThreadPoolExecutor(workers) as pool:
        for n, pdf in enumerate(pdfs, 1):
            start = time.time()
            text = only_this_act(ocr_pdf(pdf, pool), titles[pdf.name])
            pdf.with_suffix(".txt").write_text(text, encoding="utf-8")
            print(f"{n}/{len(pdfs)} {pdf.stem}: {len(text)} characters, {time.time() - start:.0f}s", flush=True)


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------

def long_words(text: str) -> list[str]:
    return re.findall(r"[a-z]{4,}", text.lower())


def merge(records, folder: Path, out: Path, min_quality: float):
    # Quality = share of longer words that also appear in the Acts we already had as proper text.
    known = {w for r in records if len(r["text"]) >= MIN_TEXT_CHARS and "text_source" not in r for w in long_words(r["text"])}
    added, left_out = 0, []
    for r in missing(records):
        txt = folder / f"{key(r)}.txt"
        text = txt.read_text(encoding="utf-8") if txt.exists() else ""
        words = long_words(text)
        quality = sum(w in known for w in words) / len(words) if words else 0.0
        if len(text) < 300 or quality < min_quality:
            left_out.append((r["title"], len(text), round(quality, 2)))
            continue
        r["text"] = f"{r['text']} {text}"
        r["text_source"] = "ocr"  # may contain reading mistakes; check against the PDF before quoting
        r["ocr_quality"] = round(quality, 3)
        added += 1
    with open(out, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f"Added text to {added} records, wrote {out}")
    for title, size, quality in left_out:
        print(f"Left out: {title} ({size} characters, quality {quality})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["download", "ocr", "merge"])
    ap.add_argument("--data", type=Path, default=HERE / "legislation.jsonl")
    ap.add_argument("--work", type=Path, default=HERE / "act_pdfs", help="folder for the PDFs and OCR text")
    ap.add_argument("--out", type=Path, default=HERE / "legislation_full.jsonl", help="file written by merge")
    ap.add_argument("--min_quality", type=float, default=0.8, help="leave out Acts that OCR read worse than this")
    ap.add_argument("--workers", type=int, default=4, help="pages read at the same time")
    args = ap.parse_args()
    records = load(args.data)
    if args.step == "download":
        download(records, args.work)
    elif args.step == "ocr":
        ocr(records, args.work, args.workers)
    else:
        merge(records, args.work, args.out, args.min_quality)
