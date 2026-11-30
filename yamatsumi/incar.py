"""
Shared INCAR reader and editor (ADR 0013).

VASP accepts several ';'-separated assignments on one line and treats text
after '!' or '#' as a comment. Every INCAR read or rewritten by yamatsumi
goes through this module, so a tag is always found, and removed, as one
assignment: never by testing how a line starts, which used to remove the
neighbours of a tag together with it (EDIFF took ENCUT along) or miss a tag
that was not first on its line.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .errors import NEBError


def _split_comment(line: str) -> Tuple[str, str]:
    """(code, comment) of one line; the comment keeps its '!'/'#' marker."""
    cuts = [i for i in (line.find("!"), line.find("#")) if i >= 0]
    if not cuts:
        return line.rstrip("\n"), ""
    i = min(cuts)
    return line[:i], line[i:].rstrip("\n")


def _assignments(code: str) -> List[Tuple[Optional[str], str]]:
    """(TAG or None, fragment text) for every ';'-separated fragment of *code*."""
    out = []
    for fragment in code.split(";"):
        text = fragment.strip()
        if "=" in text:
            key = text.partition("=")[0].strip().upper()
            out.append((key or None, text))
        else:
            out.append((None, text))
    return out


def iter_assignments(lines: Iterable[str]):
    """Yield (1-based line number, TAG, value string) for every assignment."""
    for number, raw in enumerate(lines, start=1):
        code, _ = _split_comment(raw)
        for key, text in _assignments(code):
            if key is not None:
                yield number, key, text.partition("=")[2].strip()


def get_tag(lines: Iterable[str], tag: str) -> Optional[str]:
    """Value string of the last assignment to *tag* (case insensitive), or None."""
    value = None
    for _, key, val in iter_assignments(lines):
        if key == tag.upper():
            value = val
    return value


def duplicate_tags(lines: Iterable[str]) -> Dict[str, List[int]]:
    """{TAG: [line numbers]} for every tag assigned more than once."""
    seen: Dict[str, List[int]] = {}
    for number, key, _ in iter_assignments(lines):
        seen.setdefault(key, []).append(number)
    return {key: numbers for key, numbers in seen.items() if len(numbers) > 1}


def check_incar_tags_unique(copy_dir: Path) -> None:
    """
    Raise NEBError if CopyDir/INCAR assigns any tag more than once.

    Which of two assignments VASP uses is not something yamatsumi relies on
    (ADR 0013): a repeated tag is a mistake either way, and reading it
    differently from VASP could let a relaxation past the single-point
    guard. --allow-vasp-relaxation does not switch this check off.
    """
    incar_path = Path(copy_dir) / "INCAR"
    if not incar_path.is_file():
        return
    with open(incar_path) as fh:
        lines = fh.readlines()
    dups = duplicate_tags(lines)
    if not dups:
        return
    details = "; ".join(
        f"{tag} on lines {' and '.join(str(n) for n in numbers)}"
        for tag, numbers in sorted(dups.items())
    )
    raise NEBError(
        f"{incar_path} assigns a tag more than once ({details}). Keep one "
        "assignment per tag: which one VASP would use is not something "
        "yamatsumi relies on (docs/adr/0013)."
    )


def edit_incar(
    lines: Iterable[str], remove: Iterable[str], append: Iterable[str]
) -> List[str]:
    """
    Return *lines* with every assignment to a tag in *remove* deleted and
    *append* added at the end.

    Other assignments on the same line are kept, with the line's comment. A
    line whose assignments are all removed is dropped with its comment,
    which belonged to them. Lines without assignments are kept verbatim.
    """
    drop = {t.upper() for t in remove}
    out: List[str] = []
    for raw in lines:
        code, comment = _split_comment(raw)
        frags = _assignments(code)
        if not any(key is not None for key, _ in frags):
            out.append(raw if raw.endswith("\n") else raw + "\n")
            continue
        kept = [text for key, text in frags if text and key not in drop]
        if len(kept) == sum(1 for _, text in frags if text):
            out.append(raw if raw.endswith("\n") else raw + "\n")
            continue
        if kept:
            out.append(" ; ".join(kept) + (f" {comment}" if comment else "") + "\n")
    out.extend(append)
    return out
