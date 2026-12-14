"""Deterministic sentence spans for response-level semantic watermarking."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class SentenceSpan:
    """A non-whitespace span in a response and whether it may be rewritten."""

    start: int
    end: int
    text: str
    rewritable: bool = True


_FENCED_CODE = re.compile(
    r"(?ms)^[ \t]*(?P<fence>`{3,}|~{3,})[^\n]*\n.*?^[ \t]*(?P=fence)[ \t]*$"
)
_LIST_PREFIX = re.compile(r"^([ \t]*(?:[-*+]|\d+[.)])[ \t]+)(.*?)(\r?\n)?$")
_HEADING_PREFIX = re.compile(r"^([ \t]*#{1,6}[ \t]+)(.*?)(\r?\n)?$")
_ABBREVIATIONS = {
    "dr", "mr", "mrs", "ms", "prof", "sr", "jr", "st", "vs", "etc",
    "inc", "ltd", "no", "fig", "eq", "e.g", "i.e", "u.s", "a.m", "p.m",
}
_CLOSING = "\"'”’)]}»"
_SENTENCE_ENDINGS = ".!?。！？…"


def split_response_sentences(response: str) -> list[SentenceSpan]:
    """Split prose into sentence spans while keeping fenced code as fixed units.

    Paragraph breaks, Markdown list items, and headings form boundaries. Fenced
    code blocks are included in the sentence-level average but are never offered
    to the text rewriter.
    """
    if not isinstance(response, str):
        raise ValueError("response must be text")
    spans: list[SentenceSpan] = []
    cursor = 0
    for code_match in _FENCED_CODE.finditer(response):
        spans.extend(_split_prose_region(response[cursor:code_match.start()], cursor))
        start, end = _trim_bounds(response, code_match.start(), code_match.end())
        if start < end:
            spans.append(SentenceSpan(start, end, response[start:end], rewritable=False))
        cursor = code_match.end()
    spans.extend(_split_prose_region(response[cursor:], cursor))
    return sorted(spans, key=lambda span: span.start)


def _split_prose_region(text: str, offset: int) -> list[SentenceSpan]:
    spans: list[SentenceSpan] = []
    pending_start: int | None = None
    pending_parts: list[tuple[int, int]] = []
    line_offset = 0

    def flush_pending() -> None:
        nonlocal pending_start, pending_parts
        if pending_start is None:
            return
        block_start = pending_start
        block_end = pending_parts[-1][1]
        spans.extend(_split_prose_block(text, offset, block_start, block_end))
        pending_start = None
        pending_parts = []

    for line in text.splitlines(keepends=True):
        line_start = line_offset
        line_end = line_start + len(line)
        line_offset = line_end
        content = line.rstrip("\r\n")
        if not content.strip():
            flush_pending()
            continue

        list_match = _LIST_PREFIX.match(line)
        if list_match:
            flush_pending()
            content_start = line_start + list_match.start(2)
            content_end = line_start + list_match.end(2)
            spans.extend(_split_prose_block(text, offset, content_start, content_end))
            continue

        heading_match = _HEADING_PREFIX.match(line)
        if heading_match:
            flush_pending()
            content_start = line_start + heading_match.start(2)
            content_end = line_start + heading_match.end(2)
            start, end = _trim_bounds(text, content_start, content_end)
            if start < end:
                spans.append(
                    SentenceSpan(offset + start, offset + end, text[start:end], rewritable=False)
                )
            continue

        if pending_start is None:
            pending_start = line_start
        pending_parts.append((line_start, line_end))

    flush_pending()
    if not text and not spans:
        return []
    return spans


def _split_prose_block(
    text: str, offset: int, block_start: int, block_end: int
) -> list[SentenceSpan]:
    start, end = _trim_bounds(text, block_start, block_end)
    if start >= end:
        return []
    spans: list[SentenceSpan] = []
    sentence_start = start
    index = start
    while index < end:
        if text[index] not in _SENTENCE_ENDINGS:
            index += 1
            continue
        punctuation_end = index + 1
        while (
            punctuation_end < end
            and text[punctuation_end] in _SENTENCE_ENDINGS
        ):
            punctuation_end += 1
        while punctuation_end < end and text[punctuation_end] in _CLOSING:
            punctuation_end += 1
        next_start = punctuation_end
        while next_start < end and text[next_start].isspace():
            next_start += 1
        if next_start == punctuation_end:
            index = punctuation_end
            continue
        if text[index] == "." and _is_abbreviation_or_decimal(text, index, end):
            index = punctuation_end
            continue
        if sentence_start < punctuation_end:
            sentence_text = text[sentence_start:punctuation_end].strip()
            if sentence_text:
                left = sentence_start
                while left < punctuation_end and text[left].isspace():
                    left += 1
                right = punctuation_end
                while right > left and text[right - 1].isspace():
                    right -= 1
                spans.append(
                    SentenceSpan(offset + left, offset + right, text[left:right])
                )
        sentence_start = next_start
        index = next_start

    tail_start, tail_end = _trim_bounds(text, sentence_start, end)
    if tail_start < tail_end:
        spans.append(
            SentenceSpan(
                offset + tail_start,
                offset + tail_end,
                text[tail_start:tail_end],
            )
        )
    return spans


def _is_abbreviation_or_decimal(text: str, period_index: int, end: int) -> bool:
    if (
        period_index > 0
        and period_index + 1 < end
        and text[period_index - 1].isdigit()
        and text[period_index + 1].isdigit()
    ):
        return True
    token_start = period_index - 1
    while token_start >= 0 and (text[token_start].isalpha() or text[token_start] == "."):
        token_start -= 1
    token = text[token_start + 1 : period_index].strip(".").casefold()
    return token in _ABBREVIATIONS or (len(token) == 1 and token.isalpha())


def _trim_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end
