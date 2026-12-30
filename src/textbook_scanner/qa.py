"""Ground-truth search coverage and edit-distance metrics, not accuracy by text length."""

import math
import re
import unicodedata
from statistics import median


_WRAPPED_HYPHEN = re.compile(
    r"(?<=[^\W\d_])[-\u00ad][ \t]*(?:\r?\n[ \t]*)+(?=[^\W\d_])"
)
_SOFT_WRAP = re.compile(r"(?<=\w)\u00ad[ \t]*\r?\n[ \t]*(?=\w)")
_NEWLINE_HYPHEN = re.compile(
    r"([A-Za-zÄÖÜäöüß0-9]+)-[ \t]*(?:\r?\n[ \t]*)+([A-Za-zÄÖÜäöüß0-9]+)"
)
_SPACE_HYPHEN = re.compile(r"([A-Za-zÄÖÜäöüß]{2,})- +([A-Za-zÄÖÜäöüß]{2,})")
_GERMAN_ORDINAL_DATE = re.compile(
    r"\b(\d{1,2})\.(Januar|Februar|März|Maerz|April|Mai|Juni|Juli|August|"
    r"September|Oktober|November|Dezember)\b"
)
# Some PDF text layers emit a soft hyphen even for retained coordination
# hyphens ("Staats\u00ad und Bürger").
_SOFT_COORDINATION = re.compile(
    r"\b([A-Za-zÄÖÜäöüß]{3,})\u00ad[ \t]*(?:\r?\n[ \t]*)?"
    r"(?=(?:und|oder)\b[ \t]+[A-ZÄÖÜ])"
)
# ASCII control chars (excluding \t, \n, \f, \r) and Private Use Area icon glyphs.
# Keep \f (form feed): OCRmyPDF sidecars use \f to separate pages.
_CONTROL_AND_PUA = re.compile(r"[\x00-\x08\x0b\x0e-\x1f\ue000-\uf8ff]+")
_MULTI_HSPACE = re.compile(r"[ \t]{2,}")
# Dictionary/vocabulary lines with IPA transcriptions use "|" as an entry
# separator ("Frühstück | have breakfast"); do not treat that as pronoun "I".
_IPA_ENTRY = re.compile(r"\[[^\]]{2,40}\]")
_OCR_PIPE_PRONOUN = re.compile(
    r"(?:(?<=^)|(?<=[\s(\"'“‘]))\|(?=(?:['’](?:m|ve|ll|d)\b)|\s+(?:"
    r"am|was|were|have|had|will|would|can|could|shall|should|shouldn['’]t|"
    r"couldn['’]t|wouldn['’]t|won['’]t|can['’]t|don['’]t|didn['’]t|haven['’]t|"
    r"do|did|know|knew|think|thought|want|wanted|wonder|wondered|ask|asked|"
    r"like|liked|love|loved|enjoy|hate|need|needed|feel|felt|hope|hoped|"
    r"mean|meant|believe|wish|guess|suppose|remember|used|got|went|saw|made|"
    r"said|told|arrived|study|studied|speak|spoke|live|lived|read|write|wrote|"
    r"learn|learned|play|played|work|worked|watch|watched|use|listen|start|"
    r"finish|try|help|meet|see|hear|call|talk|visit|"
    r"just|really|always|never|also|still|often|only"
    r")\b)"
)
_UNICODE_HYPHENS = str.maketrans(
    {
        "\u2010": "-",  # hyphen
        "\u2011": "-",  # non-breaking hyphen
    }
)
# Only convert U+2212 (minus sign) to ASCII hyphen when it immediately ends a
# wrapped word at a line break, preserving inline math/unit minus signs.
_LINEBREAK_MINUS = re.compile(r"(?<=[^\W\d_])\u2212(?=[ \t]*\r?\n)")
_LIGATURES = str.maketrans(
    {
        "ﬀ": "ff",
        "ﬁ": "fi",
        "ﬂ": "fl",
        "ﬃ": "ffi",
        "ﬄ": "ffl",
        "ﬅ": "st",
        "ﬆ": "st",
    }
)
_BETWEEN_LETTERS = re.compile(r"(?<=[^\W\d_])(?=[^\W\d_])")

# Shared German + English coordinating words that follow a real hyphen
# ("Staats- und", "pre- and") and must not be glued onto the preceding word.
# NOTE: Do NOT add prefixes like "deutsch" or "anti" to newline-hyphen blocking,
# because German wraps single words like "Deutsch-\nland" and "anti-\nfaschistisch".
COORDINATING_RIGHT = frozenset(
    {
        "und",
        "oder",
        "bis",
        "bzw",
        "sowie",
        "wie",
        "als",
        "vom",
        "zum",
        "zur",
        "and",
        "or",
        "to",
        "nor",
    }
)

# Additional German/English function words that follow a suspended hyphen
# ("Vor- statt Nachteile", "mit- ohne Risiko") ONLY when an explicit space
# follows the hyphen (`- `). Do NOT merge these into COORDINATING_RIGHT:
# newline wraps such as "da-\nmit", "ent-\ngegen", "da-\nfür", "Werk-\nstatt",
# "an-\nstatt", "ab-\nsondern" must still join into single words.
SPACE_COORDINATING_RIGHT = frozenset(
    {
        "statt",
        "anstatt",
        "beziehungsweise",
        "respektive",
        "ohne",
        "gegen",
        "für",
        "aber",
        "sondern",
        "nicht",
        "versus",
        "vs",
        "mit",
    }
)

# Only used for inline space-after-hyphen artifacts ("DDR- Bürgern", "self- control"),
# never to block legitimate newline wraps like "Deutsch-\nland".
INLINE_COMPOUND_PREFIXES = frozenset(
    {
        "self",
        "well",
        "non",
        "multi",
        "cross",
        "mid",
        "pre",
        "post",
        "ns",
        "us",
        "eu",
        "ddr",
        "brd",
        "spd",
        "cdu",
        "csu",
        "fdp",
        "sed",
    }
)


# A short fragment alone is ambiguous at a printed line break (Eu-ropa,
# well-ness). Only retain a hard hyphen for known pairs or abbreviations.
_WRAPPED_COMPOUNDS = frozenset({
    "well-known", "well-being", "well-established", "well-defined",
    "self-control", "self-esteem", "self-confidence", "self-aware",
    "cross-border", "cross-cultural", "post-war", "pre-war",
})


_COORDINATED_WRAP = re.compile(
    r"[-\u00ad][ \t]*\r?\n[ \t]*(?=(?:"
    + "|".join(sorted(COORDINATING_RIGHT, key=len, reverse=True))
    + r")\b)",
    re.IGNORECASE,
)
_NUMERIC_HYPHEN_WRAP = re.compile(r"(?<=\d)[-\u00ad][ \t]*\r?\n[ \t]*(?=\d)")


def _join_newline_break(match: re.Match[str]) -> str:
    left, right = match.group(1), match.group(2)
    # Keep real hyphens before uppercase, digits and German/English
    # coordinating conjunctions; coordinated hyphenation becomes "- word".
    if right[0].isupper() or right[0].isdigit() or left[-1].isdigit():
        return match.group(0)
    if right.lower() in COORDINATING_RIGHT:
        return f"{left}- {right}"
    # Genuine English compounds like "well-known" / "self-control" keep their
    # hyphen when the wrap happens at the hyphen; other wraps join the word.
    compound = f"{left}-{right}"
    if compound.lower() in _WRAPPED_COMPOUNDS or (
        left.isupper() and left.lower() in INLINE_COMPOUND_PREFIXES
    ):
        return compound
    return left + right


def _join_space_break(match: re.Match[str]) -> str:
    left, right = match.group(1), match.group(2)
    if right.lower() in COORDINATING_RIGHT or right.lower() in SPACE_COORDINATING_RIGHT:
        return f"{left}- {right}"
    if right[0].isupper() or left.lower() in INLINE_COMPOUND_PREFIXES:
        return f"{left}-{right}"
    return left + right


def strip_pdf_artifacts(text: str) -> str:
    """Remove non-printing control chars and Private Use Area icon glyphs."""
    if not text or not _CONTROL_AND_PUA.search(text):
        return text
    cleaned_lines: list[str] = []
    for line in text.split("\n"):
        if _CONTROL_AND_PUA.search(line):
            line = _CONTROL_AND_PUA.sub(" ", line)
            line = _MULTI_HSPACE.sub(" ", line).strip()
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


_GERMAN_AM_PIPE = re.compile(r"(?<=\w)([ \t]+\|[ \t]+am[ \t]+[A-ZÄÖÜ])")


def fix_ocr_pipe_pronoun(text: str) -> str:
    """Repair ``|`` misread for English pronoun ``I`` outside tables and IPA entries."""
    if not text or "|" not in text:
        return text
    lines: list[str] = []
    for line in text.split("\n"):
        stripped = line.lstrip()
        if (
            stripped.startswith("| ")
            and line.count("|") >= 2
            and stripped.rstrip().endswith("|")
        ) or _IPA_ENTRY.search(line):
            lines.append(line)
        else:
            # Preserve German separator pipes like "Text | am Montag".
            if _GERMAN_AM_PIPE.search(line):
                sentinel = "\x00PIPE\x00"
                protected = _GERMAN_AM_PIPE.sub(
                    lambda m: m.group(1).replace("|", sentinel, 1), line
                )
                lines.append(
                    _OCR_PIPE_PRONOUN.sub("I", protected).replace(sentinel, "|")
                )
            else:
                lines.append(_OCR_PIPE_PRONOUN.sub("I", line))
    return "\n".join(lines)


def dehyphenate_text(text: str) -> str:
    """Join wrapped/spaced soft-hyphens while preserving German/English compounds."""
    if not text:
        return text
    text = strip_pdf_artifacts(text)
    if "\u2212" in text:
        text = _LINEBREAK_MINUS.sub("-", text)
    text = text.translate(_UNICODE_HYPHENS).translate(_LIGATURES)
    if "-" in text or "\u00ad" in text:
        text = _SOFT_COORDINATION.sub(r"\1- ", text)
        text = _SOFT_WRAP.sub("", text)
        text = _NEWLINE_HYPHEN.sub(_join_newline_break, text)
        text = text.replace("\u00ad", "")
        text = _SPACE_HYPHEN.sub(_join_space_break, text)
    if "." in text:
        text = _GERMAN_ORDINAL_DATE.sub(r"\1. \2", text)
    text = fix_ocr_pipe_pronoun(text)
    return text


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def _validation_form(text: str) -> str:
    """Normalize a validation input without doing display cleanup."""
    value = unicodedata.normalize("NFC", text or "").replace("\x00", " ")
    value = _GERMAN_ORDINAL_DATE.sub(r"\1. \2", value)
    value = _COORDINATED_WRAP.sub("- ", value)
    value = _NUMERIC_HYPHEN_WRAP.sub("-", value)
    value = _WRAPPED_HYPHEN.sub("\x00", value)
    value = value.replace("\u00ad", "")
    return normalize(value)


def split_sidecar_pages(text: str) -> list[str]:
    """Split a published OCR sidecar on form feeds and trim page line breaks."""
    return [part.strip("\r\n") for part in (text or "").split("\f")]


def phrase_check(text: str, phrases: list[str]) -> dict:
    # A printed wrap can stand for a real hyphen or an unbroken word. Mark it
    # without changing the text layer or losing the match's position in the page.
    normalized = _validation_form(text)
    prepared = []
    for phrase in phrases:
        normalized_phrase = _validation_form(phrase)
        if normalized_phrase:
            prepared.append((phrase, normalized_phrase))
    matches = []
    for _, normalized_phrase in prepared:
        pattern = re.escape(normalized_phrase)
        pattern = _BETWEEN_LETTERS.sub("\x00?", pattern).replace(r"\-", "[-\x00]")
        matches.append(
            re.search(r"(?<![\w\x00])" + pattern + r"(?![\w\x00])", normalized)
        )
    positions = [match.start() if match else -1 for match in matches]
    missing = [
        original
        for (original, _), position in zip(prepared, positions, strict=True)
        if position < 0
    ]
    return {
        "expected_phrases": len(prepared),
        "missing_phrases": missing,
        "phrase_recall": (len(prepared) - len(missing)) / len(prepared)
        if prepared
        else None,
        "expected_order_retained": positions == sorted(positions)
        if not missing and prepared
        else None,
    }


# Diagnostic-only thresholds calibrated on the 2026-12-30 audit corpus (38
# synthetic + 53 real pages): flat English PDF renders max |roll| = 0.33 deg
# and max |kx| = 0.0056; clean/degraded synthetic renders max |roll| = 0.26 deg;
# every 3-deg synthetic skew page exceeded 1.8 deg roll and every perspective
# page exceeded 0.012 |kx|. Advisory telemetry only; never drives geometry.
LAYOUT_WARP_ROLL_ADVISORY_DEG = 0.5
LAYOUT_WARP_KEYSTONE_ADVISORY_KX = 0.010


def layout_warp_advisory(warp: object | None) -> dict | None:
    """Return non-destructive QA telemetry for PP-DocLayoutV4 warp predictions.

    Accepts a ``LayoutWarpParams`` instance or a mapping/object exposing
    ``roll_deg``, ``roll_confidence``, ``shear_deg``, ``kx`` and ``ky``.
    Returns ``None`` when no finite prediction is available. The flags are
    advisory diagnostics only and must not alter page geometry or ordering.
    """
    if warp is None:
        return None

    def field(name: str) -> object | None:
        if isinstance(warp, dict):
            return warp.get(name)
        return getattr(warp, name, None)

    def number(name: str, default: float | None = None) -> float:
        value = field(name)
        if value is None:
            if default is not None:
                return default
            raise TypeError(name)
        # bool is an int subclass; never coerce telemetry flags into numbers.
        if isinstance(value, bool):
            raise TypeError(name)
        return float(value)

    try:
        roll = number("roll_deg")
        confidence = number("roll_confidence", 0.0)
        shear = number("shear_deg")
        kx = number("kx")
        ky = number("ky")
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in (roll, confidence, shear, kx, ky)):
        return None
    flags: list[str] = []
    if abs(roll) >= LAYOUT_WARP_ROLL_ADVISORY_DEG:
        flags.append("layout_skew_suspected")
    if abs(kx) >= LAYOUT_WARP_KEYSTONE_ADVISORY_KX:
        flags.append("layout_keystone_suspected")
    return {
        "roll_deg": round(roll, 3),
        "roll_confidence": round(confidence, 3),
        "shear_deg": round(shear, 3),
        "kx": round(kx, 4),
        "ky": round(ky, 4),
        "flags": flags,
    }


def ocr_page_warnings(texts: list[str]) -> list[str | None]:
    counts = [sum(not char.isspace() for char in text) for text in texts]
    nonblank = [count for count in counts if count]
    low_threshold = median(nonblank) * 0.15 if len(nonblank) >= 4 else 0
    return [
        "no_text" if not count else "low_text" if count < low_threshold else None
        for count in counts
    ]


def edit_distance(a, b) -> int:
    previous = list(range(len(b) + 1))
    for i, item in enumerate(a, 1):
        current = [i]
        for j, other in enumerate(b, 1):
            current.append(
                min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (item != other))
            )
        previous = current
    return previous[-1]


def error_rates(reference: str, recognized: str) -> dict:
    a, b = normalize(reference), normalize(recognized)
    return {
        "word_error_rate": edit_distance(a.split(), b.split()) / max(1, len(a.split())),
        "character_error_rate": edit_distance(a, b) / max(1, len(a)),
    }
