"""Generates a cheaper candidate for a Task: a compressed prompt routed to the
cheap model tier. This is deliberately simple (regex filler-stripping) — the
point of the MVP is the quality gate around the optimization, not a
state-of-the-art compressor."""

import re

from tokenpilot.providers import CHEAP_MODEL, PRICE_TABLE

# (pattern, replacement) pairs applied in order. Case-insensitive; each strips
# a filler word/phrase that carries no instruction-following signal.
_FILLER_REPLACEMENTS = [
    (r"(?i)\bin order to\b", "to"),
    (r"(?i)\bi would like you to\b", ""),
    (r"(?i)\bcould you please\b", ""),
    (r"(?i)\bplease\b", ""),
    (r"(?i)\bkindly\b", ""),
    (r"(?i)\bjust\b", ""),
    (r"(?i)\bsimply\b", ""),
    (r"(?i)\bbasically\b", ""),
    (r"(?i)\bactually\b", ""),
    (r"(?i)\breally\b", ""),
    (r"(?i)\bvery\b", ""),
    (r"(?i)\bcarefully and politely\b", ""),
    (r"(?i)\bcarefully\b", ""),
    (r"(?i)\bpolitely\b", ""),
]


# Triple-backtick code: either a block running to the next line holding only a
# closing fence, or code closed on the same line. A block must open at the start
# of a line (after any indentation, list or quote markers), so ``` mentioned in
# prose does not open one. An unclosed block runs to the end of the template, so
# ambiguous text is left alone rather than damaged.
_FENCE = re.compile(
    r"^[ \t]*(?:(?:[-*+]|\d+[.)])[ \t]+|>[ \t]*)*"
    r"(`{3,})[^`\n]*$.*?(?:^[ \t]*\1`*[ \t\r]*$|\Z)"
    r"|(`{3,})[^\n]+?\2",
    re.MULTILINE | re.DOTALL,
)


def _compress_line(line: str) -> str:
    body = line.lstrip(" \t")
    indent = line[: len(line) - len(body)]
    for pattern, replacement in _FILLER_REPLACEMENTS:
        body = re.sub(pattern, replacement, body)
    # Collapse whitespace left behind by the deletions above.
    return indent + re.sub(r"[ \t]+", " ", body).lstrip(" ")


def _compress_prose(text: str) -> str:
    text = "\n".join(_compress_line(line) for line in text.split("\n"))
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text)


def compress_prompt(template: str) -> str:
    """Strips filler and extra whitespace, keeping fenced code blocks and the
    leading indentation of every line as written."""
    parts = []
    pos = 0
    for fence in _FENCE.finditer(template):
        parts += [_compress_prose(template[pos:fence.start()]), fence.group()]
        pos = fence.end()
    parts.append(_compress_prose(template[pos:]))
    # Drop leading blank lines only, so an indented first line stays aligned.
    return re.sub(r"\A\s*\n", "", "".join(parts)).rstrip()


def generate_candidates(task) -> list:
    """Returns candidate specs ({"prompt_template": ..., "model": ...}) for
    every PRICE_TABLE model whose input price is below the baseline's, ordered
    cheapest-first, each with filler stripped from the prompt template."""
    baseline_price = PRICE_TABLE[task.baseline_model]["input_per_mtok"]
    prompt = compress_prompt(task.prompt_template)
    cheaper = sorted(
        (m for m, p in PRICE_TABLE.items() if p["input_per_mtok"] < baseline_price),
        key=lambda m: PRICE_TABLE[m]["input_per_mtok"],
    )
    return [{"prompt_template": prompt, "model": m} for m in cheaper]


def generate_candidate(task) -> dict:
    """Returns the cheapest candidate (kept for backward compatibility). Falls
    back to the cheap tier when nothing is cheaper than the baseline."""
    candidates = generate_candidates(task)
    if candidates:
        return candidates[0]
    return {"prompt_template": compress_prompt(task.prompt_template), "model": CHEAP_MODEL}
