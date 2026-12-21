"""Deterministic, model-free grounding checks (Stage A: pure functions, not yet wired into the app).

What these checks establish
---------------------------
They compare *terms* (named entities, acronyms, numbers, dates, citation indices) in a
question or an answer against the text of retrieved chunks. The result ``supported``
means one thing only: **the checked terms are present in the evidence**. It does not
mean the answer is true, and it does not mean the evidence entails the answer. In
particular, an answer that rearranges entities that are all present in the evidence
("Aldrin was the first to step onto the Moon") is reported as ``supported``.

Two stages
----------
* Pre-generation: :func:`check_premise` looks at the *question* against all retrieved
  chunks. It recommends rejection only when **every** strong anchor in the question is
  absent from the evidence.
* Post-generation: :func:`check_answer` looks at the *answer* against the chunks the
  model was given: citation indices, and terms in the answer that appear nowhere in the
  evidence. Question terms are deliberately NOT exempt (the Mars answer repeats "Mars"
  from the question).

Statuses returned here are recommendations. A later integration stage decides what each
mode (warn / enforce) does with ``rejected``; nothing in this module changes an answer.

Heuristics (all deterministic, none exact)
------------------------------------------
Capitalisation-based entity detection, a light plural/possessive stemmer, number-word
handling for 0-20 and the tens, and the sentence-initial exclusions below are
heuristics. Several known limitations are documented in docstrings and pinned by tests
named ``known_limitation``; this is not an exhaustive list. In particular the number parser
is deliberately minimal and its edge cases (for example ``twenty-first``, version strings such
as ``2.0.1``, comma-separated lists without spaces, two-digit years, slash dates) are neither
documented individually nor covered by tests.

Merging stages: :func:`combine` (kept unchanged) ranks ``not_checked`` below ``supported``, so
a ``supported`` pre-stage result combined with a pure-abstention post-stage result would be
reported as ``supported``. :func:`merge_stages` is the abstention-aware merge intended for the
response: the status describes the answer, so an unchecked answer is never reported as
``supported`` on the strength of the question alone.

This module imports only the standard library and performs no I/O.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Iterable, List, Literal, Optional, Sequence, Set, Tuple

GroundingStatus = Literal["not_checked", "supported", "warning", "rejected"]
Severity = Literal["info", "warning", "failure"]
Stage = Literal["pre", "post"]

GROUNDING_NOTE = (
    "Checks term presence in retrieved text only. They do not verify that an answer is true "
    "or entailed by the evidence."
)

_STATUS_RANK = {"not_checked": 0, "supported": 1, "warning": 2, "rejected": 3}


# --------------------------------------------------------------------------- data


@dataclass(frozen=True)
class Anchors:
    """Terms extracted from a piece of text. All terms are folded (lower-case, no accents)."""

    names: FrozenSet[str] = frozenset()      # strong: capitalised mid-sentence, not a common word
    acronyms: FrozenSet[str] = frozenset()   # strong: ALL-CAPS (>= 2 letters) or letter+digit tokens
    numbers: FrozenSet[str] = frozenset()    # strong: canonical numbers ("1969", "20", "3.1")
    dates: FrozenSet[str] = frozenset()      # strong: month names used as dates ("july")
    initial: FrozenSet[str] = frozenset()    # weak: sentence-initial / also-seen-lowercase capitalised words

    def strong(self) -> List[Tuple[str, str]]:
        """(kind, term) pairs for every strong anchor, in a stable order."""
        out: List[Tuple[str, str]] = []
        for kind, terms in (("name", self.names), ("acronym", self.acronyms),
                            ("number", self.numbers), ("date", self.dates)):
            out.extend((kind, t) for t in sorted(terms))
        return out


@dataclass(frozen=True)
class EvidenceIndex:
    """Folded term sets over the evidence chunks (union, plus per chunk for attribution)."""

    tokens: FrozenSet[str]
    numbers: FrozenSet[str]
    per_chunk_tokens: Tuple[FrozenSet[str], ...]
    per_chunk_numbers: Tuple[FrozenSet[str], ...]
    n_chunks: int


@dataclass(frozen=True)
class CitationMarker:
    start: int
    end: int
    indices: Tuple[int, ...]   # as written, 1-based, in order


@dataclass(frozen=True)
class CitationInfo:
    markers: Tuple[CitationMarker, ...]
    cited: Tuple[int, ...]     # valid indices, sorted, unique
    invalid: Tuple[int, ...]   # out-of-range indices (including 0), sorted, unique


@dataclass(frozen=True)
class Finding:
    code: str
    severity: Severity
    term: Optional[str]
    detail: str


@dataclass(frozen=True)
class GroundingResult:
    status: GroundingStatus
    stage: Stage
    findings: Tuple[Finding, ...] = ()
    citations: Optional[CitationInfo] = None
    note: str = GROUNDING_NOTE


# ------------------------------------------------------------------ text helpers

_INVISIBLE = re.compile("[\u00ad\u200b\u200c\u200d\u2060\ufeff]")
_DASHES = re.compile("[\u2010\u2011\u2012\u2013\u2014\u2015\u2212]")
_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
                         "\u201c": '"', "\u201d": '"', "\u201e": '"'})


def _clean(text: Optional[str]) -> str:
    """NFKC, drop invisible characters (BOM, soft hyphen, zero-width), unify quotes and dashes.
    Case is preserved."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = _INVISIBLE.sub("", text)
    text = _DASHES.sub("-", text)
    return text.translate(_QUOTES)


def _strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def fold_text(text: Optional[str]) -> str:
    """Canonical comparison form: cleaned, accent-stripped, lower-cased."""
    return _strip_accents(_clean(text)).lower()


def light_stem(token: str) -> str:
    """Conservative plural/possessive stemmer (heuristic).

    Only plural endings of words longer than four letters are touched, so "mars" stays
    "mars" while "moons" -> "moon" and "cities" -> "city". Verb endings are not stemmed.
    """
    t = token.lower()
    if t.endswith("'s"):
        t = t[:-2]
    t = t.strip("'")
    if len(t) <= 4:
        return t
    if t.endswith("ies") and len(t) >= 6:
        return t[:-3] + "y"
    if t.endswith(("sses", "xes", "zes", "ches", "shes")):
        return t[:-2]
    if t.endswith("s") and not t.endswith(("ss", "us", "is")):
        return t[:-1]
    return t


# Words that are never entity anchors even when capitalised.
_STOP = frozenset("""
a an the and or but nor so yet if then than that this these those there here it its he she they we you i
me my your his her their our him them us who whom whose what which when where why how is are was were be
been being am do does did done has have had having can could will would shall should may might must of in
on at to for from by with about as into onto over under after before during between among through per via
not no yes also however therefore thus hence moreover furthermore although though while because since
unless until according based given please provide explain describe list give state tell define summarize
summarise compare identify name show find answer question source sources note context document documents
passage text chunk unfortunately sorry instead otherwise overall additionally some any all each every both
many most other another such only just even still more less much very
""".split())

_MONTHS_FULL = ("january", "february", "march", "april", "may", "june", "july", "august",
                "september", "october", "november", "december")
_MONTH_ABBR = {"jan": "january", "feb": "february", "mar": "march", "apr": "april", "jun": "june",
               "jul": "july", "aug": "august", "sep": "september", "sept": "september",
               "oct": "october", "nov": "november", "dec": "december"}
_MONTH_CANON: Dict[str, str] = {m: m for m in _MONTHS_FULL}
_MONTH_CANON.update(_MONTH_ABBR)
_MONTH_NUMBER = {i + 1: m for i, m in enumerate(_MONTHS_FULL)}

_MONTH_RE = re.compile(r"\b(" + "|".join(sorted(_MONTH_CANON, key=len, reverse=True)) + r")\b\.?", re.I)

_WORD = re.compile(r"[^\W_]+(?:['\-][^\W_]+)*", re.UNICODE)
_ORDINAL_OR_DECADE = re.compile(r"^\d+(?:st|nd|rd|th|s)$", re.I)
_LIST_MARK = re.compile(r"^\s*(?:\d+[.)]|[-*\u2022])\s+")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")

# The body is bounded and may not contain "[": an unbounded `[^\]]*` is quadratic on long runs of
# unclosed "[Source " (measured: ~100 s at 160k characters). Real markers are a few characters long.
_MARKER = re.compile(r"\[\s*sources?(?![a-z])([^\[\]]{0,60})\]", re.I)
_PLAIN_SOURCE_REF = re.compile(r"\bsources?\s+\d+(?:\s*(?:,|and|&)\s*\d+)*", re.I)


def _iter_words(text: str) -> List[List[str]]:
    """Words of ``text`` (case preserved), each as a list of hyphen-split parts.
    A trailing possessive 's is removed. Pure-digit parts are kept; callers skip them."""
    words: List[List[str]] = []
    for m in _WORD.finditer(text):
        w = m.group(0)
        if w.lower().endswith("'s"):
            w = w[:-2]
        parts = [p for p in w.split("-") if p]
        if parts:
            words.append(parts)
    return words


def _sentences(text: str) -> List[str]:
    out: List[str] = []
    for line in re.split(r"[\r\n]+", text):
        line = _LIST_MARK.sub("", line)
        for sentence in _SENT_SPLIT.split(line):
            sentence = sentence.strip()
            if sentence:
                out.append(sentence)
    return out


def _remove_citation_text(text: str) -> str:
    """Remove [Source N] markers and plain 'Source N' references so they are not read as terms."""
    return _PLAIN_SOURCE_REF.sub(" ", _MARKER.sub(" ", text))


# ----------------------------------------------------------------------- numbers

_NUM_RE = re.compile(
    r"(?:(?<![\w.,\-])(?P<neg>-))?"
    r"(?<![\w.,])(?P<int>\d{1,3}(?:,\d{3})+|\d+)(?P<frac>\.\d+)?(?:st|nd|rd|th)?(?!\w)"
)
_ISO_RE = re.compile(r"(?<![\w.,])(\d{4})-(\d{2})-(\d{2})(?!\w)")

_UNITS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
          "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
          "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
          "nineteen": 19, "twenty": 20}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
         "eighty": 80, "ninety": 90}
_SMALL = "|".join(k for k in _UNITS if k not in ("zero",) and _UNITS[k] < 10)
_WORD_NUM_RE = re.compile(
    r"\b(?:(?P<tens>" + "|".join(_TENS) + r")[\s\-]+(?P<unit>" + _SMALL + r")"
    r"|(?P<single>" + "|".join(sorted(set(_UNITS) | set(_TENS), key=len, reverse=True)) + r"))\b"
    r"(?![\s\-]+(?:hundred|thousand|million|billion|trillion)\b)"
)


def _canonical_number(neg: Optional[str], int_part: str, frac: Optional[str]) -> str:
    int_part = int_part.replace(",", "").lstrip("0") or "0"
    frac_part = (frac or "").rstrip("0")
    if frac_part == ".":
        frac_part = ""
    value = int_part + frac_part
    return ("-" + value) if neg and value != "0" else value


def _scan_numbers(folded: str, *, anchor_mode: bool) -> Tuple[Set[str], Set[str]]:
    """Canonical numbers and ISO-date month names found in already-folded text.

    * ``1,969`` and ``1969`` are equal; ``1.969`` is not (no European thousands separator);
      ``-5`` and ``5`` are distinct; ``3.10`` equals ``3.1``; ``20th`` equals ``20``.
    * Decades (``1960s``) are not numbers (they would merge with ``1960``).
    * Number words 0-20 and the tens (``twenty-one`` = 21) are recognised; a number word
      directly before hundred/thousand/million is ignored rather than mis-valued.
    * ``anchor_mode`` (question/answer side) ignores the bare word "one" ("one of the
      ...") and records only year and day of an ISO date; evidence mode records the
      month number too, so a prose date in an answer still matches an ISO date in a chunk.
    """
    numbers: Set[str] = set()
    months: Set[str] = set()

    def blank(m: "re.Match[str]") -> str:
        return " " * (m.end() - m.start())

    def handle_iso(m: "re.Match[str]") -> str:
        year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= month <= 12 and 1 <= day <= 31:
            numbers.add(_canonical_number(None, str(year), None))
            numbers.add(_canonical_number(None, str(day), None))
            months.add(_MONTH_NUMBER[month])
            if not anchor_mode:
                numbers.add(str(month))
        else:
            return m.group(0)  # not a real date: leave it to the generic scan
        return blank(m)

    text = _ISO_RE.sub(handle_iso, folded)

    for m in _NUM_RE.finditer(text):
        numbers.add(_canonical_number(m.group("neg"), m.group("int"), m.group("frac")))

    for m in _WORD_NUM_RE.finditer(text):
        if m.group("tens"):
            numbers.add(str(_TENS[m.group("tens")] + _UNITS[m.group("unit")]))
        else:
            word = m.group("single")
            if anchor_mode and word == "one":
                continue
            value = _TENS.get(word, _UNITS.get(word))
            numbers.add(str(value))
    return numbers, months


def normalize_number(raw: str) -> Optional[str]:
    """Canonical form of a single number written as digits or words, else None.

    Returns None when ``raw`` holds no number or more than one (so it never guesses).
    """
    numbers, _ = _scan_numbers(fold_text(raw), anchor_mode=False)
    return next(iter(numbers)) if len(numbers) == 1 else None


# ------------------------------------------------------------------------ months


def _anchor_months(cleaned: str) -> Set[str]:
    """Month names used as dates in a question/answer (canonical full names).

    A full month name counts when it is capitalised (and not an unadjacent sentence-initial
    word such as "May I ...") or is next to a number; an abbreviation counts only when next
    to a number. Lower-case "may"/"march" with no number are ordinary words and ignored.
    """
    found: Set[str] = set()
    for m in _MONTH_RE.finditer(cleaned):
        raw = m.group(1)
        canon = _MONTH_CANON[raw.lower()]
        before, after = cleaned[:m.start()], cleaned[m.end():]
        adjacent = bool(re.search(r"\d(?:st|nd|rd|th)?\s*(?:of\s+)?$", before, re.I)
                        or re.match(r"\s*\d", after))
        if adjacent:
            found.add(canon)
            continue
        if raw.lower() in _MONTH_ABBR and raw.lower() not in _MONTHS_FULL:
            continue  # abbreviations need a number
        initial = bool(re.search(r"(?:^|[.!?]\s|[\r\n])[\"'(\[]*$", before))
        if raw[0].isupper() and not initial:
            found.add(canon)
    return found


def _evidence_months(folded: str) -> Set[str]:
    found: Set[str] = set()
    for m in _MONTH_RE.finditer(folded):
        raw = m.group(1)
        canon = _MONTH_CANON[raw]
        if raw in _MONTHS_FULL:
            found.add(canon)
        else:
            before, after = folded[:m.start()], folded[m.end():]
            if re.search(r"\d(?:st|nd|rd|th)?\s*(?:of\s+)?$", before) or re.match(r"\s*\d", after):
                found.add(canon)
    return found


# ---------------------------------------------------------------------- anchors


def extract_anchors(text: Optional[str]) -> Anchors:
    """Extract strong and weak anchor terms from a question or an answer.

    Conservative rules (heuristic):
    * A capitalised word counts as a *name* only in a non-initial sentence position, and
      only if it is not a stop/instruction word and its lower-case form does not also occur
      in the same text. Sentence-initial capitalised words and words also seen in lower case
      are *weak* (``initial``); they never drive a rejection.
    * ALL-CAPS tokens (>= 2 letters) and letter+digit tokens (HS256, A4) are *acronyms*, also
      when sentence-initial.
    * A sentence with no lower-case letters (a heading in capitals) yields no names/acronyms.
    * Lower-case words and lower-case-initial names ("iPhone") are never anchors.
    * Citation markers ("[Source 1]", "Source 2") and list numbering are not terms.
    * Month names are *dates*, not names (see ``_anchor_months``).
    """
    cleaned = _remove_citation_text(_clean(text))
    if not cleaned.strip():
        return Anchors()

    sentences = _sentences(cleaned)

    lower_seen: Set[str] = set()
    for sentence in sentences:
        for parts in _iter_words(sentence):
            for part in parts:
                if part[:1].islower():
                    lower_seen.add(fold_text(part))

    names: Set[str] = set()
    acronyms: Set[str] = set()
    weak: Set[str] = set()

    for sentence in sentences:
        if not any(c.islower() for c in sentence):
            continue
        for word_index, parts in enumerate(_iter_words(sentence)):
            for part_index, part in enumerate(parts):
                if part.isdigit() or _ORDINAL_OR_DECADE.match(part):
                    continue
                folded = fold_text(part)
                if folded in _STOP or folded in _MONTH_CANON or len(folded) < 2:
                    continue
                has_digit = any(c.isdigit() for c in part)
                has_alpha = any(c.isalpha() for c in part)
                letters = sum(c.isalpha() for c in part)
                if (part.isupper() and letters >= 2) or (has_digit and has_alpha):
                    acronyms.add(folded)
                    continue
                if part[0].isupper() and not part.isupper():
                    initial = word_index == 0 and part_index == 0
                    if initial or folded in lower_seen:
                        weak.add(folded)
                    else:
                        names.add(folded)

    # Scan the sentence text (list numbering already removed), not the raw text.
    scanned = "\n".join(sentences)
    numbers, iso_months = _scan_numbers(fold_text(scanned), anchor_mode=True)
    dates = _anchor_months(scanned) | iso_months

    return Anchors(
        names=frozenset(names),
        acronyms=frozenset(acronyms),
        numbers=frozenset(numbers),
        dates=frozenset(dates),
        initial=frozenset(weak - names - acronyms),
    )


# --------------------------------------------------------------------- evidence


def _chunk_terms(text: str) -> Tuple[FrozenSet[str], FrozenSet[str]]:
    cleaned = _clean(text)
    # PDF text often hyphenates across lines ("informa-\ntion"): index the joined form too.
    variants = [cleaned, re.sub(r"(\w)-[ \t]*\r?\n\s*(\w)", r"\1\2", cleaned)]
    tokens: Set[str] = set()
    numbers: Set[str] = set()
    for variant in variants:
        folded = _strip_accents(variant).lower()
        for parts in _iter_words(folded):
            whole = "-".join(parts)
            if not whole.isdigit():
                tokens.add(light_stem(whole))
            for part in parts:
                if not part.isdigit():
                    tokens.add(light_stem(part))
        nums, iso_months = _scan_numbers(folded, anchor_mode=False)
        numbers |= nums
        tokens |= {light_stem(m) for m in iso_months | _evidence_months(folded)}
    return frozenset(tokens), frozenset(numbers)


def build_evidence_index(chunk_texts: Sequence[Optional[str]]) -> EvidenceIndex:
    """Index the evidence chunks. Order matters: chunk i is "Source i+1" for citation checks."""
    per_tokens: List[FrozenSet[str]] = []
    per_numbers: List[FrozenSet[str]] = []
    for text in chunk_texts:
        tokens, numbers = _chunk_terms(text if text is not None else "")
        per_tokens.append(tokens)
        per_numbers.append(numbers)
    all_tokens: Set[str] = set().union(*per_tokens) if per_tokens else set()
    all_numbers: Set[str] = set().union(*per_numbers) if per_numbers else set()
    return EvidenceIndex(
        tokens=frozenset(all_tokens),
        numbers=frozenset(all_numbers),
        per_chunk_tokens=tuple(per_tokens),
        per_chunk_numbers=tuple(per_numbers),
        n_chunks=len(per_tokens),
    )


def _is_present(kind: str, term: str, tokens: Iterable[str], numbers: Iterable[str]) -> bool:
    """Whole-token membership (never substring): 'mars' is not found in 'marsh'."""
    if kind == "number":
        return term in numbers
    return light_stem(term) in tokens


_PAGE_REF = re.compile(r"page\s+(\S.*)", re.I)
_FILE_EXTENSION = re.compile(r"[^.\s].*\.[A-Za-z0-9]{1,10}$")


def _mask_references(text: str, references: Optional[Sequence[str]]) -> str:
    """Blank out literal references (a filename, "Page 2") so they are not read as factual terms.

    Each reference is matched whole and case-insensitively (runs of spaces match any whitespace)
    and replaced by spaces of the same length, so offsets are unchanged. Only the exact string is
    masked: a bare stem ("mars" for ``mars.txt``) or a different page number stays a normal term.
    A ``Page N`` reference also matches the prompt's own form ``Page: N``; "Page 2" never masks
    "Page 12".
    """
    if not references or not text:
        return text
    for ref in sorted({r for r in references if r and r.strip()}, key=len, reverse=True):
        page = _PAGE_REF.fullmatch(ref.strip())
        if page:
            body = r"page(?:\s*:\s*|\s+)" + r"\s+".join(re.escape(w) for w in page.group(1).split())
        else:
            body = r"\s+".join(re.escape(w) for w in ref.split())
        pattern = r"(?<![\w.\-])" + body + r"(?![\w\-])"
        text = re.sub(pattern, lambda m: " " * len(m.group(0)), text, flags=re.I)
    return text


# ------------------------------------------------------------------- pre-stage


def check_premise(question: Optional[str], evidence: EvidenceIndex,
                  references: Optional[Sequence[str]] = None) -> GroundingResult:
    """Pre-generation check of a question's strong anchors against the evidence.

    * no evidence chunks            -> ``not_checked`` (the zero-retrieval path handles this)
    * no strong anchors             -> ``not_checked`` (nothing reliable to check)
    * every strong anchor present   -> ``supported`` (terms present; says nothing about truth)
    * some present, some absent     -> ``warning``
    * EVERY strong anchor absent    -> ``rejected`` (recommendation only)

    Pass an index over *all retrieved* chunks, not just the ones that will fit the prompt, so
    a name found only in a dropped chunk is not reported missing.

    ``references`` are literal strings (filenames, "Page 2") that are masked in the question
    before its anchors are extracted; see :func:`evidence_references`.

    Cannot detect: false premises built from common words or lower-case text, aliases
    (a question about "the Red Planet" yields absent anchors -> a false refusal), or wrong
    relations between entities that are all present.
    """
    if evidence.n_chunks == 0:
        return GroundingResult("not_checked", "pre",
                               (Finding("no_evidence", "info", None, "No evidence chunks to check against."),))

    strong = extract_anchors(_mask_references(question or "", references)).strong()
    if not strong:
        return GroundingResult("not_checked", "pre", (Finding(
            "premise_no_anchors", "info", None,
            "The question has no named entities, acronyms, numbers or dates that can be checked."),))

    absent = [(k, t) for k, t in strong if not _is_present(k, t, evidence.tokens, evidence.numbers)]
    if not absent:
        return GroundingResult("supported", "pre", (Finding(
            "premise_terms_present", "info", None,
            "All named terms in the question appear in the retrieved text (presence only)."),))

    findings = tuple(
        Finding("premise_term_absent",
                "failure" if len(absent) == len(strong) else "warning", t,
                f"'{t}' ({k}) does not appear in the retrieved text.")
        for k, t in absent
    )
    status: GroundingStatus = "rejected" if len(absent) == len(strong) else "warning"
    return GroundingResult(status, "pre", findings)


# ------------------------------------------------------------------ post-stage

# Specific refusal phrases only. Generic words such as "sorry", "not available" or "not mention"
# are deliberately absent: on their own they say nothing about whether a claim follows.
_ABSTENTION_MARKERS = (
    "not available in the provided documents", "not available in the documents",
    "not available in the context", "not available in the provided context",
    "could not find", "couldn't find", "cannot answer", "can't answer",
    "do not know", "don't know", "does not mention", "do not mention", "doesn't mention",
    "no information", "not enough information", "insufficient information",
    "does not contain", "do not contain",
)


def is_abstention(answer: Optional[str]) -> bool:
    """True if the answer contains a specific refusal phrase (substring match on fixed phrases).

    This only detects the *phrase*. It does not decide that the answer is a pure refusal:
    :func:`check_answer` skips its term checks only when, in addition, the answer names no
    strong anchor that is present in the evidence (so "does not mention Mars, but Neil
    Armstrong walked on Mars" is still checked).
    """
    folded = fold_text(answer)
    return any(marker in folded for marker in _ABSTENTION_MARKERS)


def parse_citations(answer: Optional[str], n_sources: int) -> CitationInfo:
    """Find ``[Source N]`` markers (also ``[Source 1, 2]``, ``[Sources 1 and 3]``).

    Indices are 1-based. Index 0 or above ``n_sources`` is invalid. Bracketed forms only;
    "(Source 1)" and plain "Source 1" are not markers.
    """
    markers: List[CitationMarker] = []
    valid: Set[int] = set()
    invalid: Set[int] = set()
    for m in _MARKER.finditer(answer or ""):
        numbers = tuple(int(x) for x in re.findall(r"\d{1,9}", m.group(1)))
        if not numbers:
            continue
        markers.append(CitationMarker(m.start(), m.end(), numbers))
        for n in numbers:
            (valid if 1 <= n <= n_sources else invalid).add(n)
    return CitationInfo(tuple(markers), tuple(sorted(valid)), tuple(sorted(invalid)))


def _claim_sentences(answer: str, markers: Sequence[CitationMarker]) -> List[Optional[str]]:
    """The sentence each marker follows. Markers usually come after the final full stop
    ("... Armstrong. [Source 1]"), so the claim is the last sentence before the marker; adjacent
    markers share one claim."""
    claims: List[Optional[str]] = []
    previous_end = 0
    last_claim: Optional[str] = None
    for marker in markers:
        segment = _PLAIN_SOURCE_REF.sub(" ", answer[previous_end:marker.start])
        sentences = _sentences(segment)
        if sentences:
            last_claim = sentences[-1]
        claims.append(last_claim)
        previous_end = marker.end
    return claims


def check_answer(answer: Optional[str], evidence: EvidenceIndex,
                 n_sources: Optional[int] = None,
                 references: Optional[Sequence[str]] = None) -> GroundingResult:
    """Post-generation check of an answer against the evidence the model was given.

    ``evidence`` must be built from the selected chunks in prompt order, so that
    ``[Source N]`` is chunk N. Findings:

    * ``citation_out_of_range``  failure  - marker points at a source that does not exist
    * ``answer_term_absent``     failure  - a strong anchor of the answer is in no chunk
    * ``answer_term_absent_weak``warning  - a weak (sentence-initial) capitalised word is in no chunk
    * ``citation_missing``       warning  - a non-abstaining answer carries no marker
    * ``citation_misattributed`` warning  - a strong anchor of the cited sentence is in the
                                            evidence, but not in the chunk(s) cited for it

    Status: ``rejected`` if any failure, else ``warning`` if any warning, else ``supported``.
    ``supported`` means only that the checked terms are present; relations between them,
    and any claim made without a capitalised name, number or date, are not examined.

    ``references`` are literal strings (filenames, "Page 2") that are masked in the answer before
    anchors are extracted, so "According to notes.txt" is not an unsupported term. Metadata is
    never evidence: only the chunk content is indexed.

    Special cases, returned before any of the checks above:

    * Empty answer: ``not_checked`` with an ``empty_answer`` finding.
    * Pure abstention (the answer contains a refusal phrase from :func:`is_abstention` and
      names no strong anchor that is present in the evidence): ``not_checked`` with a single
      ``abstention`` finding. It is not ``supported``, because nothing was verified. An answer
      that contains a refusal phrase AND an evidence-backed strong anchor is not a pure
      abstention and goes through the normal checks. Residual limitation: a claim about terms
      absent from the evidence, written next to a refusal phrase, is not examined.
    * No evidence chunks: ``not_checked`` with a ``no_evidence`` finding.
    """
    text = answer or ""
    if not text.strip():
        return GroundingResult("not_checked", "post",
                               (Finding("empty_answer", "info", None, "The answer is empty."),))
    scan = _mask_references(text, references)   # same length as ``text``: offsets still line up
    if is_abstention(text) and not any(
            _is_present(kind, term, evidence.tokens, evidence.numbers)
            for kind, term in extract_anchors(scan).strong()):
        # A refusal phrase and no evidence-backed named term: a pure abstention. It is reported as
        # "not_checked" (nothing was verified), not "supported".
        # Residual limitation: a claim about terms absent from the evidence, written next to a
        # refusal phrase ("The documents do not mention it, but Mars is red."), is not examined.
        return GroundingResult("not_checked", "post", (Finding(
            "abstention", "info", None, "The answer declines to answer; nothing further was checked."),))
    if evidence.n_chunks == 0:
        return GroundingResult("not_checked", "post",
                               (Finding("no_evidence", "info", None, "No evidence chunks to check against."),))

    n = evidence.n_chunks if n_sources is None else n_sources
    citations = parse_citations(text, n)
    findings: List[Finding] = []

    for index in citations.invalid:
        findings.append(Finding("citation_out_of_range", "failure", str(index),
                                f"The answer cites [Source {index}], but only {n} source(s) were provided."))
    if not citations.markers:
        findings.append(Finding("citation_missing", "warning", None, "The answer contains no [Source N] citation."))

    anchors = extract_anchors(scan)
    for kind, term in anchors.strong():
        if not _is_present(kind, term, evidence.tokens, evidence.numbers):
            findings.append(Finding("answer_term_absent", "failure", term,
                                    f"'{term}' ({kind}) in the answer does not appear in the retrieved text."))
    for term in sorted(anchors.initial):
        if not _is_present("name", term, evidence.tokens, evidence.numbers):
            findings.append(Finding("answer_term_absent_weak", "warning", term,
                                    f"'{term}' in the answer does not appear in the retrieved text."))

    claims = _claim_sentences(scan, citations.markers)
    seen: Set[Tuple[str, int, str]] = set()
    for marker, claim in zip(citations.markers, claims):
        cited = [i for i in marker.indices if 1 <= i <= min(n, evidence.n_chunks)]
        if not cited or not claim:
            continue
        for kind, term in extract_anchors(claim).strong():
            if not _is_present(kind, term, evidence.tokens, evidence.numbers):
                continue  # already reported as absent from all evidence
            in_cited = any(
                _is_present(kind, term, evidence.per_chunk_tokens[i - 1], evidence.per_chunk_numbers[i - 1])
                for i in cited)
            key = (term, marker.start, kind)
            if not in_cited and key not in seen:
                seen.add(key)
                label = ", ".join(f"Source {i}" for i in cited)
                findings.append(Finding(
                    "citation_misattributed", "warning", term,
                    f"'{term}' ({kind}) is in the retrieved text but not in the cited chunk ({label})."))

    findings.sort(key=lambda f: (f.code, f.term or ""))
    if any(f.severity == "failure" for f in findings):
        status: GroundingStatus = "rejected"
    elif any(f.severity == "warning" for f in findings):
        status = "warning"
    else:
        findings.append(Finding("answer_terms_present", "info", None,
                                "Checked terms in the answer appear in the retrieved text (presence only)."))
        status = "supported"
    return GroundingResult(status, "post", tuple(findings), citations)


def combine(pre: Optional[GroundingResult], post: Optional[GroundingResult]) -> GroundingResult:
    """Merge the two stages: the more severe status wins; findings are concatenated.

    ``stage`` is the stage that decided the status (``pre`` only if it is strictly more
    severe than ``post``). With neither stage present the result is ``not_checked``.
    """
    if pre is None and post is None:
        return GroundingResult("not_checked", "pre")
    if pre is None:
        return post  # type: ignore[return-value]
    if post is None:
        return pre
    decisive = pre if _STATUS_RANK[pre.status] > _STATUS_RANK[post.status] else post
    return GroundingResult(decisive.status, decisive.stage, pre.findings + post.findings, post.citations)


# ------------------------------------------------------------ evidence text (B2)

_CONTROL_RUNS = re.compile(r"[\s\x00-\x1f\x7f]+")


def _single_line(value: Any) -> str:
    """A metadata value as one trimmed line ("" for None, booleans or blanks)."""
    if value is None or isinstance(value, bool):
        return ""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return _CONTROL_RUNS.sub(" ", str(value)).strip()


def _chunk_parts(chunk: Any) -> Tuple[Any, Any, Any]:
    """(text, filename, page) of a retrieval dict or object; None for anything missing."""
    if chunk is None:
        return None, None, None
    if hasattr(chunk, "get"):
        text, metadata = chunk.get("text"), chunk.get("metadata")
    else:
        text, metadata = getattr(chunk, "text", None), getattr(chunk, "metadata", None)
    if not hasattr(metadata, "get"):
        return text, None, None
    return text, metadata.get("filename"), metadata.get("page")


def evidence_texts(chunks: Sequence[Any]) -> List[str]:
    """Factual evidence per chunk, in order, ready for :func:`build_evidence_index`.

    Only the chunk *content* is evidence. Filename and page are metadata: they identify the
    source but are not a statement of fact, so they are never indexed. (A document stored as
    ``mars-mission.txt`` that never mentions Mars must not support a claim about Mars, and a page
    number must not support an unrelated number.) A chunk with no content therefore indexes
    to ``""``.

    Each chunk is a mapping or an object with ``text`` and ``metadata``. Missing attributes and
    ``None`` chunks give ``""``; positions are preserved so ``[Source N]`` numbering is unchanged.
    The content is untrusted data and is returned verbatim (``None`` becomes empty).
    """
    return ["" if text is None else str(text) for text, _, _ in map(_chunk_parts, chunks)]


def evidence_references(chunks: Sequence[Any]) -> List[str]:
    """Literal source references the model was shown: each filename and each ``Page N``.

    Only a filename that carries an extension (``notes.txt``, ``mars-notes.pdf``) is a reference.
    A bare name such as ``Mars`` would be indistinguishable from the factual term, so it is not
    masked. A name that is only an extension (``.env``) or ends with a dot is not one either.

    Pass the result as ``references`` to :func:`check_premise` / :func:`check_answer`, which mask
    these exact strings so an answer such as "According to notes.txt, page 2 ..." is not
    penalised for naming the file or page it was given. Metadata is flattened to one line, so it
    cannot add lines or terms of its own. The list is de-duplicated and keeps first-seen order.
    A different page number, or only the file's stem, is not masked and is checked as usual.
    """
    out: List[str] = []
    for chunk in chunks:
        _, filename, page = _chunk_parts(chunk)
        name = _single_line(filename)
        pg = _single_line(page)
        for ref in (name if _FILE_EXTENSION.fullmatch(name) else "", f"Page {pg}" if pg else ""):
            if ref and ref not in out:
                out.append(ref)
    return out


# ------------------------------------------------------------------ merging (B2)


def has_abstention(result: Optional[GroundingResult]) -> bool:
    """True if ``result`` carries the ``abstention`` finding (the answer declined to answer)."""
    return result is not None and any(f.code == "abstention" for f in result.findings)


def merge_stages(pre: Optional[GroundingResult], post: Optional[GroundingResult]) -> GroundingResult:
    """Merge the pre- and post-stage results into the one result reported for a response.

    The status describes the *answer*. Rules, in order:

    1. Neither stage: ``not_checked``. Only one stage: that result, unchanged.
    2. ``pre`` must have stage ``"pre"`` and ``post`` stage ``"post"``; otherwise ``ValueError``
       (a caller mistake, not a data condition).
    3. Post is a pure abstention: ``not_checked`` (stage ``post``). The answer makes no claim, so
       it is neither supported nor unsupported; the pre-stage findings are kept for transparency.
    4. Post is ``not_checked`` for another reason (empty answer, no evidence): the answer was not
       examined. If the pre-stage found a problem (``warning`` / ``rejected``) that result stands
       (stage ``pre``); otherwise ``not_checked``.
    5. Post was checked: the more severe status wins; ``pre`` is decisive only when strictly more
       severe. A premise problem with a faithful answer therefore stays visible (conflicting
       stages resolve to the worse one, and every finding is kept).

    Findings are ``pre`` then ``post``, never deduplicated. Citation information comes from
    ``post``. :func:`combine` is unchanged and does not apply rules 3-4.
    """
    if pre is None and post is None:
        return GroundingResult("not_checked", "pre")
    if pre is not None and pre.stage != "pre":
        raise ValueError(f"pre-stage result has stage {pre.stage!r}, expected 'pre'")
    if post is not None and post.stage != "post":
        raise ValueError(f"post-stage result has stage {post.stage!r}, expected 'post'")
    if pre is None:
        return post  # type: ignore[return-value]
    if post is None:
        return pre

    findings = pre.findings + post.findings
    if has_abstention(post):
        return GroundingResult("not_checked", "post", findings, post.citations)
    if post.status == "not_checked":
        if _STATUS_RANK[pre.status] >= _STATUS_RANK["warning"]:
            return GroundingResult(pre.status, "pre", findings, post.citations)
        return GroundingResult("not_checked", "post", findings, post.citations)
    decisive = pre if _STATUS_RANK[pre.status] > _STATUS_RANK[post.status] else post
    return GroundingResult(decisive.status, decisive.stage, findings, post.citations)
