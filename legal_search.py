"""
Find the passages of legislation that best match a question (the "retrieval" in RAG).

Plain Python, no extra packages:
  python legal_search.py "What does section 2(2) of the Companies (Beneficial Interests) Act 1983 define?"

How it works:
  1. Each Act is cut into passages that follow its sections and schedules.
  2. BM25 scores how well the words of the question match each passage; rare words count more.
  3. Passages get extra credit when the question names their Act, section or schedule.
"""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

# Has text for many more Acts than legislation.jsonl; see fetch_missing_text.py
DEFAULT_PATH = Path(__file__).resolve().parent / "legislation_full.jsonl"

MIN_TEXT_CHARS = 1000  # shorter records hold only a title, a URL and a date
MAX_CHARS = 1500
OVERLAP = 300
MIN_CHARS = 150  # shorter pieces, such as a lone heading, are joined to the next one

# BM25 settings (standard values)
K1, B = 1.2, 0.75
# Extra credit, as a share of the best word-match score for the question
ACT_BONUS, SECTION_BONUS, SCHEDULE_BONUS = 1.0, 0.5, 0.3

STOPWORDS = set(
    "a an and are as at be been by can did do does for from had has have how if in into is it its may "
    "must of on or shall should such than that the their them then there these this those to under upon "
    "was were what when where which who whom why will with would act section sections".split()
)


@dataclass
class Passage:
    title: str
    label: str  # e.g. "Section 313" or "Schedule 1"; "" when unknown
    text: str
    url: str = ""
    ocr: bool = False  # read from a scanned PDF, so it may contain mistakes


def normalise(s: str) -> str:
    return s.lower().replace("’", "'").replace("'", "")


def tokens(s: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z]+|\d+[a-z]*", normalise(s)):
        if w in STOPWORDS:
            continue
        # Light stemming, so that "repealed" matches "repeal" and "companies" matches "company"
        for end, new in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", "e"), ("s", "")):
            if w.endswith(end) and len(w) - len(end) >= 4:
                w = w[: -len(end)] + new
                break
        out.append(w.rstrip("e") if len(w) > 4 else w)
    return out


def short_title(title: str) -> str:
    """Title without notes such as "(repealed 5.11.1993)", as comparable words."""
    title = re.sub(r"\((?:repealed|revoked)[^)]*\)", "", title, flags=re.I)
    return " ".join(re.findall(r"[a-z0-9]+", normalise(title)))


# ---------------------------------------------------------------------------
# Cutting Acts into passages
# ---------------------------------------------------------------------------

# The source text is one long line: "... Heading 313 1 The court may ...".
_NUMBER = re.compile(r"(?<= )(\d{1,4}[A-Z]{0,2}) (?=(?:1 )?[A-Z“(\[])")
_NOT_A_HEADING = re.compile(
    r"(?:\b(?:sections?|subsections?|paragraphs?|articles?|rules?|regulations?|schedules?|parts?|chapters?|class|table|"
    r"nos?|and|or|to|of|in|by|the|january|february|march|april|may|june|july|august|september|october|november|"
    r"december|c|ss?|\d{1,3}[a-z]*)\.?|[,(“])$",
    re.I,
)
_REPEALED = re.compile(r"(?: ?\.){4,} ?")  # rows of dots stand for repealed text
_SCHEDULE = re.compile(r"\bSCHEDULES? (\d{1,2}[A-Z]?)\b|\b(?:FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH) SCHEDULE\b|\bSCHEDULE\b")
_ORDINALS = dict(FIRST="1", SECOND="2", THIRD="3", FOURTH="4", FIFTH="5", SIXTH="6", SEVENTH="7", EIGHTH="8")


def _section_starts(body: str) -> list[tuple[int, str]]:
    """Positions of section numbers: the strongest run of candidates that counts upwards.

    Subsections are numbered too, so a candidate is worth more when it looks like a section:
    "313 1 The court" (first subsection follows) or "Repeal 5 The" (a heading comes before).
    """
    cands = []
    for m in _NUMBER.finditer(body):
        before = body[max(0, m.start() - 20) : m.start()].rstrip()
        if _NOT_A_HEADING.search(before) or re.fullmatch(r"1[89]\d\d|20\d\d", m.group(1)):  # the second is a year
            continue
        strong = body.startswith("1 ", m.end()) or before[-1:].isalnum() or before[-1:] in ")”"
        n, suffix = re.match(r"(\d+)([A-Z]*)", m.group(1)).groups()
        cands.append((m.start(), int(n), suffix, m.group(1), 2.0 if strong else 0.5))
    if not cands:
        return []
    # Best chain ending at each candidate; looking back 400 candidates keeps huge Acts fast.
    best, prev = [c[4] for c in cands], [-1] * len(cands)
    for i, (_, n, suffix, _, weight) in enumerate(cands):
        for j in range(max(0, i - 400), i):
            pn, ps = cands[j][1], cands[j][2]
            if n > pn or (n == pn and suffix > ps):
                score = best[j] + weight - min(0.1 * (n - pn), 0.5)  # skipping numbers costs a little
                if score > best[i]:
                    best[i], prev[i] = score, j
    i = max(range(len(cands)), key=best.__getitem__)
    chain = []
    while i >= 0:
        chain.append((cands[i][0], cands[i][3]))
        i = prev[i]
    return chain[::-1]


def _windows(text: str) -> list[str]:
    """Split a long section into overlapping windows that end at a sentence or space."""
    if len(text) <= MAX_CHARS:
        return [text]
    out, start = [], 0
    while start < len(text):
        end = min(start + MAX_CHARS, len(text))
        if end < len(text):
            cut = max(text.rfind(p, start + MAX_CHARS // 2, end) for p in (". ", "; "))
            end = cut + 1 if cut > 0 else max(text.rfind(" ", start + 1, end), start + 1)
        out.append(text[start:end].strip())
        if end >= len(text):
            break
        start = text.find(" ", max(end - OVERLAP, start + 1)) + 1 or end
    return out


def split_act(title: str, text: str, url: str = "", ocr: bool = False) -> list[Passage]:
    text = _REPEALED.sub(" ... ", text)
    # The schedules come last. Their start is the last heading for Schedule 1, or else the first schedule heading.
    heads = [(m.start(), m.group(1) or _ORDINALS.get(m.group(0).split()[0], "")) for m in _SCHEDULE.finditer(text)]
    first = max((pos for pos, num in heads if num == "1"), default=heads[0][0] if heads else len(text))
    body, rest = text[:first], text[first:]
    parts: list[tuple[str, str]] = []

    starts = _section_starts(body)
    if starts:
        # Include the heading, which comes just before the number.
        cuts = []
        for pos, num in starts:
            back = body.rfind(". ", max(0, pos - 120), pos)
            cuts.append((back + 2 if back >= 0 else pos, f"Section {num}"))
        parts.append(("", body[: cuts[0][0]]))
        for (pos, label), nxt in zip(cuts, [c[0] for c in cuts[1:]] + [len(body)]):
            parts.append((label, body[pos:nxt]))
    else:
        parts.append(("", body))

    marks = [(m.start(), m.group(1) or _ORDINALS.get(m.group(0).split()[0], "")) for m in _SCHEDULE.finditer(rest)]
    for (pos, num), nxt in zip(marks, [m[0] for m in marks[1:]] + [len(rest)]):
        parts.append((f"Schedule {num}".strip(), rest[pos:nxt]))

    # A heading cut off from its text can mislead the reader, so join short pieces to what follows.
    joined: list[tuple[str, str]] = []
    carry_label, carry = "", ""
    for label, t in parts:
        t = f"{carry} {t.strip()}".strip()
        label = carry_label or label
        if len(t) < MIN_CHARS:
            carry_label, carry = label, t
        else:
            joined.append((label, t))
            carry_label, carry = "", ""
    if carry:
        joined.append((carry_label, carry))
    return [Passage(title, label, w, url, ocr) for label, t in joined for w in _windows(t)]


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

class LegalSearch:
    def __init__(self, path: str | Path = DEFAULT_PATH):
        self.passages: list[Passage] = []
        self.skipped: list[str] = []  # titles of records without real text
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if len(r["text"]) < MIN_TEXT_CHARS:
                    self.skipped.append(r["title"])
                else:
                    self.passages += split_act(
                        r["title"], r["text"], r.get("contents_url", ""), r.get("text_source") == "ocr"
                    )

        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._lengths = []
        self._by_act: dict[str, list[int]] = defaultdict(list)
        for i, p in enumerate(self.passages):
            counts = Counter(tokens(f"{p.title} {p.label} {p.text}"))
            self._lengths.append(sum(counts.values()))
            for w, c in counts.items():
                self._postings[w].append((i, c))
            self._by_act[short_title(p.title)].append(i)
        self._avg = sum(self._lengths) / max(1, len(self._lengths))

    def _acts_named(self, question: str) -> list[str]:
        q = f" {short_title(question)} "
        named = [a for a in self._by_act if f" {a} " in q]
        return [a for a in named if not any(a != b and a in b for b in named)]

    def search(self, question: str, k: int = 3) -> list[tuple[float, Passage]]:
        """The k best passages, best first, as (score, passage)."""
        scores: dict[int, float] = defaultdict(float)
        n = len(self.passages)
        for w in set(tokens(question)):
            post = self._postings.get(w, [])
            idf = math.log(1 + (n - len(post) + 0.5) / (len(post) + 0.5))
            for i, c in post:
                scores[i] += idf * c * (K1 + 1) / (c + K1 * (1 - B + B * self._lengths[i] / self._avg))
        if not scores:
            return []
        top = max(scores.values())
        for act in self._acts_named(question):
            for i in self._by_act[act]:
                scores[i] += ACT_BONUS * top
        sections = {f"Section {s}" for s in re.findall(r"\bsections? (\d+[A-Z]*)", question)}
        schedules = {f"Schedule {s}" for s in re.findall(r"\bSchedule (\d+[A-Z]*)", question)}
        for i in list(scores):
            label = self.passages[i].label
            if label in sections:
                scores[i] += SECTION_BONUS * top
            elif label in schedules:
                scores[i] += SCHEDULE_BONUS * top
        best = sorted(scores, key=lambda i: (-scores[i], i))[:k]
        return [(scores[i], self.passages[i]) for i in best]


def build_prompt(question: str, passages: list[Passage]) -> str:
    """The question plus the passages found for it, ready to send to the model as the user message."""
    context = "\n\n".join(f"[{i}] {p.title}{', ' + p.label if p.label else ''}\n{p.text}" for i, p in enumerate(passages, 1))
    return (
        "You are a UK legislation assistant. Use ONLY the Context below. "
        "If the context is insufficient, say what is missing. Do not invent citations or dates. "
        "Name the Act and section you rely on.\n\n"
        f"Context:\n{context or '(no matching passages found)'}\n\nQuestion:\n{question}"
    )


def main():
    ap = argparse.ArgumentParser(description="Search the legislation for passages that match a question.")
    ap.add_argument("question")
    ap.add_argument("-k", type=int, default=3, help="number of passages to show")
    ap.add_argument("--data", default=str(DEFAULT_PATH))
    args = ap.parse_args()
    for score, p in LegalSearch(args.data).search(args.question, args.k):
        print(f"[{score:.1f}] {p.title} | {p.label or 'no section label'}\n{p.text}\n")


if __name__ == "__main__":
    main()
