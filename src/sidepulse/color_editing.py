"""Cross-platform helpers for #RRGGBB hex normalization, HSV checks, and color editing."""
from __future__ import annotations

import colorsys
import json
import re
from collections.abc import Sequence

HEX_TOKEN_RE = re.compile(r"(?<![0-9A-Fa-f])#[0-9A-Fa-f]{6}(?![0-9A-Fa-f])")
_HEX_INPUT_RE = re.compile(r"^#?[0-9A-Fa-f]{6}$")


def normalize_hex_input(value: object) -> str | None:
    """Normalize a '#RRGGBB' or 'RRGGBB' string to uppercase '#RRGGBB', or None."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not _HEX_INPUT_RE.fullmatch(cleaned):
        return None
    if not cleaned.startswith("#"):
        cleaned = f"#{cleaned}"
    return cleaned.upper()


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """Convert a '#RRGGBB' or 'RRGGBB' string to an (R, G, B) tuple in 0..255."""
    normalized = normalize_hex_input(hex_color)
    if normalized is None:
        raise ValueError(f"Invalid hex color: {hex_color!r}")
    return (
        int(normalized[1:3], 16),
        int(normalized[3:5], 16),
        int(normalized[5:7], 16),
    )


def rgb_to_hex(red: int | float, green: int | float, blue: int | float) -> str:
    """Format 0..255 RGB channel values as an uppercase '#RRGGBB' string."""
    channels = [max(0, min(255, int(round(float(value))))) for value in (red, green, blue)]
    return f"#{channels[0]:02X}{channels[1]:02X}{channels[2]:02X}"


def hex_to_hsv(hex_color: str) -> tuple[float, float, float]:
    """Return (hue_degrees, saturation, value) for a hex color."""
    red, green, blue = hex_to_rgb(hex_color)
    hue, saturation, value = colorsys.rgb_to_hsv(
        red / 255.0,
        green / 255.0,
        blue / 255.0,
    )
    return hue * 360.0, saturation, value


def _is_comment_line(line: str) -> bool:
    stripped = line.lstrip()
    if not stripped:
        return True
    if stripped.startswith((";", "//", "# ", "#\t")):
        return True
    return stripped.rstrip("\r\n") == "#"


def find_program_hex_spans(program: str) -> list[tuple[int, int, str]]:
    """Return (start, end, '#RRGGBB') spans for all hex colors on non-comment lines."""
    spans: list[tuple[int, int, str]] = []
    offset = 0
    for line in str(program).splitlines(keepends=True):
        if not _is_comment_line(line):
            for match in HEX_TOKEN_RE.finditer(line):
                spans.append(
                    (
                        offset + match.start(),
                        offset + match.end(),
                        match.group(0).upper(),
                    )
                )
        offset += len(line)
    return spans


def extract_program_hex_colors(program: str) -> list[tuple[str, int]]:
    """Return unique uppercase '#RRGGBB' colors in order with occurrence counts."""
    counts: dict[str, int] = {}
    for _, _, color in find_program_hex_spans(program):
        counts[color] = counts.get(color, 0) + 1
    return list(counts.items())


def program_color_at_index(program: str, index: int) -> str | None:
    """Return the hex color at character position `index`, or None."""
    for start, end, color in find_program_hex_spans(program):
        if start <= index <= end:
            return color
    return None


def replace_program_hex_spans(
    program: str,
    spans: Sequence[tuple[int, int]],
    new_color: str,
) -> str:
    """Replace the specified character spans in `program` with `new_color`."""
    normalized = normalize_hex_input(new_color)
    if normalized is None:
        raise ValueError(f"Invalid hex color: {new_color!r}")
    if not spans:
        return str(program)
    source = str(program)
    ordered = sorted((int(start), int(end)) for start, end in spans)
    parts: list[str] = []
    cursor = 0
    for start, end in ordered:
        if start < cursor or start < 0 or end <= start or end > len(source):
            raise ValueError(f"Invalid replacement span: {(start, end)}")
        parts.append(source[cursor:start])
        parts.append(normalized)
        cursor = end
    parts.append(source[cursor:])
    return "".join(parts)


def replace_program_hex_color(
    program: str,
    old_color: str,
    new_color: str,
) -> str:
    """Replace all occurrences of `old_color` in non-comment lines with `new_color`."""
    normalized_old = normalize_hex_input(old_color)
    if normalized_old is None:
        raise ValueError(f"Invalid hex color: {old_color!r}")
    spans = [
        (start, end)
        for start, end, color in find_program_hex_spans(program)
        if color == normalized_old
    ]
    return replace_program_hex_spans(program, spans, new_color)


def insert_or_replace_program_hex_color(
    program: str,
    new_color: str,
    selection: tuple[int, int] | None = None,
) -> tuple[str, tuple[int, int]]:
    """Insert `new_color` at `selection` or replace a selected hex token.

    Returns `(updated_program, (token_start, token_length))`.
    """
    normalized = normalize_hex_input(new_color)
    if normalized is None:
        raise ValueError(f"Invalid hex color: {new_color!r}")
    source = str(program)
    if not source.strip():
        return normalized, (0, len(normalized))

    if selection is None:
        if source.endswith("\n"):
            return f"{source}{normalized}", (len(source), len(normalized))
        return f"{source}\n{normalized}", (len(source) + 1, len(normalized))

    raw_loc, raw_len = selection
    start = max(0, min(len(source), int(raw_loc)))
    end = max(start, min(len(source), start + max(0, int(raw_len))))

    for tok_start, tok_end, _ in find_program_hex_spans(source):
        if (start == end and tok_start <= start <= tok_end) or (
            start >= tok_start and end <= tok_end
        ):
            updated = replace_program_hex_spans(source, [(tok_start, tok_end)], normalized)
            return updated, (tok_start, len(normalized))

    if start == 0 and end == 0 and not source[0].isspace():
        return f"{normalized}\n{source}", (0, len(normalized))
    if start == len(source) and end == len(source):
        if source.endswith("\n"):
            return f"{source}{normalized}", (len(source), len(normalized))
        return f"{source}\n{normalized}", (len(source) + 1, len(normalized))

    need_space_before = (
        start > 0
        and not source[start - 1].isspace()
        and source[start - 1] not in ":;"
    )
    need_space_after = (
        end < len(source)
        and not source[end].isspace()
        and source[end] != ";"
    )
    prefix = " " if need_space_before else ""
    suffix = " " if need_space_after else ""
    updated = f"{source[:start]}{prefix}{normalized}{suffix}{source[end:]}"
    token_start = start + len(prefix)
    return updated, (token_start, len(normalized))


def replace_fallback_hex_color(
    fallback_text: str,
    new_color: str,
    index: int = 0,
) -> str:
    """Replace the fallback hex color at `index` (or set it if empty)."""
    normalized = normalize_hex_input(new_color)
    if normalized is None:
        raise ValueError(f"Invalid hex color: {new_color!r}")
    tokens = [part for part in re.split(r"[\s,]+", str(fallback_text).strip()) if part]
    colors: list[str] = []
    for token in tokens:
        parsed = normalize_hex_input(token)
        if parsed is not None:
            colors.append(parsed)
    if not colors:
        return normalized
    target_index = max(0, min(len(colors) - 1, int(index)))
    colors[target_index] = normalized
    return ", ".join(colors)


def update_families_json_palette_color(
    families_json: str,
    family_index: int,
    color_index: int | None,
    new_color: str,
) -> str:
    """Update or append a '#RRGGBB' palette color in the Model families JSON."""
    normalized = normalize_hex_input(new_color)
    if normalized is None:
        raise ValueError(f"Invalid hex color: {new_color!r}")
    raw_families = json.loads(str(families_json) or "[]")
    if not isinstance(raw_families, list):
        raise ValueError("Model families JSON must be an array of family objects.")
    if not (0 <= family_index < len(raw_families)):
        raise ValueError(f"Family index out of range: {family_index}")
    entry = raw_families[family_index]
    if not isinstance(entry, dict):
        raise ValueError(f"Family #{family_index + 1} must be a JSON object.")
    raw_palette = entry.get("palette")
    if isinstance(raw_palette, str):
        palette = [part for part in re.split(r"[\s,]+", raw_palette.strip()) if part]
    elif isinstance(raw_palette, list):
        palette = list(raw_palette)
    else:
        palette = []
    if color_index is None:
        palette.append(normalized)
    else:
        if not (0 <= color_index < len(palette)):
            raise ValueError(f"Palette color index out of range: {color_index}")
        palette[color_index] = normalized
    entry["palette"] = palette
    return json.dumps(raw_families, indent=2)
