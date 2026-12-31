# manager/lookup.py
"""
Find a name in a collection's documents, and list a document's sections.

Search ranks passages by meaning, so asking for an exact name returns the pages
that use it most, and can miss the one line saying it was removed. A lookup
finds every place that has the name and sorts them by what the text says: it
changed, it is documented, it is used in code, or it is only mentioned.
"""
import re
from collections.abc import Iterator
from dataclasses import dataclass

from manager.passages import FENCE, HEADING

GROUPS = ("changed", "documented", "used", "mentioned")
MAX_NAME = 200
_TEXT_CHARS = 400
_MAX_LIST = 40  # lines between a list item and the sentence above its list

_LIST_ITEM = re.compile(r"\s*(?:[-*+]|\d+[.)])\s+")
_CHANGE = re.compile(
    r"\b(?:removed|removes|removal|gone|deprecat\w*|no longer|renamed|obsolete|legacy|"
    r"dropped|unsupported|discontinued|breaking|migrat\w*|"
    r"(?:is|are|was|were|been) replaced|replaced (?:by|with)|replacement|superseded|"
    r"use \S+ instead|instead of|introduced|(?:new|added|changed) in)\b",
    re.I,
)


@dataclass(frozen=True)
class _Line:
    number: int
    text: str
    code: bool
    headings: tuple[str, ...]  # outermost first
    is_heading: bool = False


def _lines(content: str) -> Iterator[_Line]:
    """The lines of a markdown file, without its frontmatter."""
    lines = content.split("\n")
    first = 0
    if lines[0].rstrip() == "---":
        first = next((i + 1 for i, x in enumerate(lines[1:], 1) if x.rstrip() == "---"), 0)
    headings: list[tuple[int, str]] = []
    fence = ""
    for number, raw in enumerate(lines[first:], first + 1):
        text = raw.rstrip()
        mark = FENCE.match(text)
        path = tuple(h for _, h in headings)
        if fence:
            closes = (
                mark and mark.group(1)[0] == fence[0]
                and len(mark.group(1)) >= len(fence) and not mark.group(2).strip()
            )
            yield _Line(number, text, True, path)
            if closes:
                fence = ""
            continue
        if mark:
            fence = mark.group(1)
            yield _Line(number, text, True, path)
            continue
        heading = HEADING.match(text)
        if heading:
            level = len(heading.group(1))
            while headings and headings[-1][0] >= level:
                headings.pop()
            headings.append((level, heading.group(2)))
            yield _Line(number, text, False, tuple(h for _, h in headings), True)
        else:
            yield _Line(number, text, False, path)


def outline(content: str) -> dict:
    """A document's headings, each with the lines of its whole section."""
    total = len(content.rstrip("\n").split("\n"))
    sections: list[dict] = []
    for line in _lines(content):
        if line.is_heading:
            level = len(HEADING.match(line.text).group(1))
            sections.append({"level": level, "heading": line.headings[-1],
                             "lines": [line.number, total]})
    for i, section in enumerate(sections):
        for later in sections[i + 1:]:
            if later["level"] <= section["level"]:
                section["lines"][1] = later["lines"][0] - 1
                break
    return {"total_lines": total, "sections": sections}


def split_name(name: str) -> tuple[str, str]:
    """`Module.findExportByName()` is ("Module", "findExportByName")."""
    name = re.sub(r"\(.*\)$", "", name.strip().strip("`"))
    if re.fullmatch(r"v?\d+(?:\.\d+)*", name):
        return "", name
    parent, _, member = re.sub(r"#", ".", name).rpartition(".")
    return parent, member


def _pattern(name: str, flags: int = 0) -> re.Pattern:
    """The name on its own: not part of a longer word, name or version."""
    body = r"[.#]".join(re.escape(part) for part in name.split("."))
    return re.compile(rf"(?<![\w$])(?<!\w-)(?<!\d\.){body}(?![\w$]|-\w|\.\d)", flags)


def lookup(name: str, documents: list[tuple[str, str]], limit: int = 5) -> dict:
    """Every place the name is in (id, content) documents, grouped.

    Each group has at most `limit` places, one per section of a document, and
    `counts` says how many there were. Falls back to ignoring case.
    """
    parent, member = split_name(name)
    full = f"{parent}.{member}" if parent else member
    places: dict[str, list[dict]] = {}
    for flags in (0, re.I):
        places = {group: [] for group in GROUPS}
        for doc_id, content in documents:
            for group, place in _find(doc_id, content, parent, full, member, flags):
                places[group].append(place)
        if any(places.values()):
            break
    return {
        "name": full,
        "counts": {group: len(found) for group, found in places.items()},
        **{group: found[:limit] for group, found in places.items()},
    }


def _find(doc_id, content, parent, full, member, flags) -> Iterator[tuple[str, dict]]:
    exact, alone = _pattern(full, flags), _pattern(member, flags)
    if not alone.search(content):
        return
    lines = list(_lines(content))
    seen: dict[tuple, dict] = {}
    for i, line in enumerate(lines):
        # A reference page lists `findExportByName()` under a "Module" heading.
        under_parent = bool(
            parent and not line.code and alone.search(line.text)
            and any(h.strip("` ").lower() == parent.lower() for h in line.headings)
        )
        if not exact.search(line.text) and not under_parent:
            continue
        intro = _list_intro(lines, i)
        group = _group(line, intro, exact, alone if under_parent else exact)
        key = (group, line.headings)
        if key in seen and group != "changed":
            seen[key]["more_lines"].append(line.number)
            continue
        text = line.text.strip()
        if group == "changed" and intro:
            text = f"{_clip(intro.text, None)} {text}"
        place = {
            "id": doc_id,
            "heading": " > ".join(line.headings),
            "line": line.number,
            "text": _clip(text, alone),
            "more_lines": [],
        }
        seen[key] = place
        yield group, place


def _group(line: _Line, intro: _Line | None, exact: re.Pattern, hit: re.Pattern) -> str:
    if line.code:
        return "used"
    # Without the names themselves: `retval.replace` says nothing about a change.
    prose = re.sub(r"`[^`]*`", " ", exact.sub(" ", line.text))
    context = f"{prose} {_last_sentence(intro.text) if intro else ''}"
    if _CHANGE.search(context):
        return "changed"
    if line.is_heading or _defines(line.text, hit):
        return "documented"
    return "mentioned"


def _defines(text: str, name: re.Pattern) -> bool:
    """Whether a list item starts with the name, or with several names."""
    item = _LIST_ITEM.match(text)
    match = name.search(text, item.end()) if item else None
    if not match:
        return False
    # An odd number of backticks: the name is inside a code span that began here.
    before = re.sub(r"`[^`]*`", "", text[item.end():match.start()])
    return not re.search(r"\w", before.split("`")[0])


def _list_intro(lines: list[_Line], i: int) -> _Line | None:
    """For a list item, the sentence that says what the list is."""
    if lines[i].code or not _LIST_ITEM.match(lines[i].text):
        return None
    for above in reversed(lines[max(0, i - _MAX_LIST):i]):
        if above.code or above.is_heading:
            return None
        if above.text.strip() and not _LIST_ITEM.match(above.text) and not above.text.startswith((" ", "\t")):
            return above if above.text.rstrip().endswith(":") else None
    return None


def _last_sentence(text: str) -> str:
    return re.split(r"(?<=[.!?])\s+", text.strip())[-1]


def _clip(text: str, name: re.Pattern | None) -> str:
    """At most _TEXT_CHARS, around the name, or the end when there is none."""
    text = text.strip()
    if len(text) <= _TEXT_CHARS:
        return text
    match = name.search(text) if name else None
    start = max(0, match.start() - _TEXT_CHARS // 2) if match else len(text) - _TEXT_CHARS
    part = text[start:start + _TEXT_CHARS].strip()
    return f"{'…' if start else ''}{part}{'…' if start + _TEXT_CHARS < len(text) else ''}"
