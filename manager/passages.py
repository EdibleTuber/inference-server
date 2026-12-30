# manager/passages.py
"""
Split a markdown document into passages for retrieval.

Each passage is a run of whole lines with its heading path and its line range
in the file, so a search hit can be opened in place.
"""
import re
from dataclasses import dataclass

# The embedding server rejects input over its --ctx-size (2048 tokens). Dense
# code or CJK text can cost about one token per character, so MAX_CHARS plus
# the title and heading must stay under that.
TARGET_CHARS = 1200
MAX_CHARS = 1600
OVERLAP_CHARS = 200
CONTEXT_CHARS = 240

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})(.*)$")


@dataclass(frozen=True)
class Passage:
    text: str
    heading: str = ""
    start_line: int = 0  # 1-based and inclusive; 0 when it maps to no line range
    end_line: int = 0


@dataclass(frozen=True)
class _Block:
    text: str
    start: int
    end: int


def embedding_input(title: str, passage: Passage) -> str:
    """The text to embed: the passage with the context a reader would have."""
    context = title.strip()
    if passage.heading:
        context = f"{context}\n{passage.heading}"
    return f"{context[:CONTEXT_CHARS]}\n\n{passage.text}"


def split_passages(body: str, first_line: int = 1) -> list[Passage]:
    """Split a markdown body; first_line is the file line the body starts on."""
    passages: list[Passage] = []
    headings: list[tuple[int, str]] = []
    blocks: list[_Block] = []
    para: list[str] = []
    para_start = 0
    fence = ""
    pending: _Block | None = None  # a heading with nothing under it yet

    def path() -> str:
        return " > ".join(text for _, text in headings)

    def end_block(last: int) -> None:
        nonlocal para
        if para:
            blocks.append(_Block("\n".join(para), para_start, last))
            para = []

    def end_section() -> None:
        nonlocal blocks, pending
        if blocks:
            passages.extend(_pack(blocks, path()))
        elif pending is not None:
            passages.append(
                Passage(pending.text[:MAX_CHARS], path(), pending.start, pending.end)
            )
        blocks, pending = [], None

    number = first_line - 1
    for number, line in enumerate(body.split("\n"), first_line):
        line = line.rstrip("\r")
        mark = _FENCE.match(line)
        if fence:
            para.append(line)
            if (
                mark
                and mark.group(1)[0] == fence[0]
                and len(mark.group(1)) >= len(fence)
                and not mark.group(2).strip()
            ):
                fence = ""
                end_block(number)
            continue
        if mark:
            end_block(number - 1)
            fence, para, para_start = mark.group(1), [line], number
            continue
        heading = _HEADING.match(line)
        if heading:
            end_block(number - 1)
            level = len(heading.group(1))
            if pending is not None and not blocks and level > headings[-1][0]:
                pending = None  # its text lives on in the subsection's path
            end_section()
            while headings and headings[-1][0] >= level:
                headings.pop()
            headings.append((level, heading.group(2)))
            pending = _Block(heading.group(2), number, number)
        elif line.strip():
            if not para:
                para_start = number
            para.append(line)
        else:
            end_block(number - 1)
    end_block(number)
    end_section()
    return passages


def _pack(blocks: list[_Block], heading: str) -> list[Passage]:
    """Join a section's blocks into passages, repeating a short last block."""
    out: list[Passage] = []
    group: list[_Block] = []

    def size(items: list[_Block]) -> int:
        return sum(len(b.text) + 2 for b in items)

    def flush() -> None:
        text = "\n\n".join(b.text for b in group)
        out.append(Passage(text, heading, group[0].start, group[-1].end))

    for block in (piece for b in blocks for piece in _split_block(b)):
        if group and size(group) + len(block.text) > TARGET_CHARS:
            flush()
            last = group[-1]
            repeat = (
                len(group) > 1
                and len(last.text) <= OVERLAP_CHARS
                and len(last.text) + 2 + len(block.text) <= MAX_CHARS
            )
            group = [last] if repeat else []
        group.append(block)
    if group:
        flush()
    return out


def _split_block(block: _Block) -> list[_Block]:
    """Cut a block over MAX_CHARS at line ends, or inside a line if it must."""
    if len(block.text) <= MAX_CHARS:
        return [block]
    out: list[_Block] = []
    lines: list[str] = []
    start = block.start

    def flush(end: int) -> None:
        nonlocal lines
        if lines:
            out.append(_Block("\n".join(lines), start, end))
            lines = []

    for number, line in enumerate(block.text.split("\n"), block.start):
        if lines and sum(len(x) + 1 for x in lines) + len(line) > MAX_CHARS:
            flush(number - 1)
        if not lines:
            start = number
        while len(line) > MAX_CHARS:
            cut = line.rfind(" ", MAX_CHARS // 2, MAX_CHARS)
            cut = cut if cut > 0 else MAX_CHARS
            out.append(_Block(line[:cut], number, number))
            line = line[cut:].lstrip()
        lines.append(line)
    flush(block.end)
    return out
