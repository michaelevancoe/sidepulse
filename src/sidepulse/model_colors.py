"""Configurable LLM model-to-LED palette mapping and program generation."""
from __future__ import annotations

import fnmatch
import json
import math
import os
import re
import stat
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .device_writer import DeviceWriteError, MAX_LED_BYTES, MAX_LED_LINES, validate_led_text
from .models import AgentMode, AgentStatus

DEFAULT_MODEL_CYCLE_SECONDS = 2.0
MIN_MODEL_CYCLE_SECONDS = 0.5
MAX_MODEL_CYCLE_SECONDS = 30.0
DEFAULT_MODEL_BAND_LEDS = 4
MIN_MODEL_BAND_LEDS = 1
MAX_MODEL_BAND_LEDS = 8
DEFAULT_MODEL_BLANK_LEDS = 0
MIN_MODEL_BLANK_LEDS = 0
MAX_MODEL_BLANK_LEDS = 24
DEFAULT_MODEL_SATURATION_PERCENT = 100
MIN_MODEL_SATURATION_PERCENT = 0
MAX_MODEL_SATURATION_PERCENT = 100
DEFAULT_MODEL_PREVIEW_SECONDS = 10.0
MAX_MODEL_PREVIEW_SECONDS = 60.0
MODEL_BAND_HELP_TEXT = (
    "Band LEDs stay lit. Speed sets travel rate (s per 8 LEDs); "
    "Blank gap puts N dark LEDs between bands, traveling smoothly with the band "
    "(all LEDs go dark only when the gap fills the strip). "
    "Gap 0 stays the continuous wraparound ring. Multiple models or long gaps may use "
    "shorter bands, coarser steps, or drop trailing families to fit the 512-byte / 20-line limit."
)
DEFAULT_FALLBACK_PALETTE = ("#00E5FF",)
FALLBACK_MODEL_FAMILY_ID = "fallback"
FALLBACK_MODEL_FAMILY_NAME = "Fallback"
MAX_MODEL_BYTES = 128
MAX_TRANSCRIPT_MODEL_BYTES = 256 * 1024
HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
WORKING_MODES = frozenset(
    {
        AgentMode.WORKING,
        AgentMode.TOOL_RUNNING,
        AgentMode.LONG_TASK_PROGRESS,
    }
)

_MODEL_DIRECT_KEYS = (
    "model",
    "model_id",
    "modelId",
    "modelID",
    "model_name",
    "modelName",
    "selected_model",
    "selectedModel",
    "llm_model",
    "llmModel",
)
_MODEL_CONTAINER_KEYS = (
    "model_selection",
    "modelSelection",
    "config",
    "options",
    "session",
    "metadata",
    "_meta",
    "invocation",
    "message",
    "turn",
    "thread",
    "data",
    "detail",
    "payload",
    "update",
    "params",
)
_MODEL_DICT_VALUE_KEYS = (
    "model",
    "model_id",
    "modelId",
    "modelID",
    "id",
    "slug",
    "name",
)
_TRANSCRIPT_TAIL_READ_SIZE = MAX_TRANSCRIPT_MODEL_BYTES


def normalize_hex_color(value: object) -> str | None:
    """Return an uppercase #RRGGBB hex string, or None when invalid."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not HEX_COLOR_RE.fullmatch(cleaned):
        return None
    return cleaned.upper()


def normalize_palette(value: object) -> tuple[str, ...]:
    """Normalize a hex color or sequence of hex colors into a tuple."""
    if isinstance(value, str):
        items = [part for part in re.split(r"[\s,]+", value.strip()) if part]
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        return ()

    colors: list[str] = []
    for item in items:
        color = normalize_hex_color(item)
        if color is not None:
            colors.append(color)
    return tuple(colors)


def normalize_model_cycle_seconds(value: object) -> float:
    """Clamp the per-model cycle length into [0.5, 30.0] seconds."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        candidate = float(value)
        if candidate == candidate and abs(candidate) != float("inf"):
            return max(MIN_MODEL_CYCLE_SECONDS, min(MAX_MODEL_CYCLE_SECONDS, candidate))
    return DEFAULT_MODEL_CYCLE_SECONDS


def normalize_model_band_leds(
    value: object,
    *,
    max_leds: int = MAX_MODEL_BAND_LEDS,
) -> int:
    """Clamp the traveling band length into [1, max_leds]."""
    upper = max(MIN_MODEL_BAND_LEDS, min(MAX_MODEL_BAND_LEDS, int(max_leds)))
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        candidate = float(value)
        if candidate == candidate and abs(candidate) != float("inf"):
            return max(MIN_MODEL_BAND_LEDS, min(upper, int(round(candidate))))
    return min(upper, DEFAULT_MODEL_BAND_LEDS)


def normalize_model_blank_leds(value: object) -> int:
    """Clamp extra blank LEDs between bands into [0, 24]."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        candidate = float(value)
        if math.isfinite(candidate):
            return max(MIN_MODEL_BLANK_LEDS, min(MAX_MODEL_BLANK_LEDS, int(round(candidate))))
    return DEFAULT_MODEL_BLANK_LEDS


def normalize_model_saturation_percent(value: object) -> int:
    """Clamp global color saturation percentage into [0, 100]."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        candidate = float(value)
        if math.isfinite(candidate):
            return max(
                MIN_MODEL_SATURATION_PERCENT,
                min(MAX_MODEL_SATURATION_PERCENT, int(round(candidate))),
            )
    return DEFAULT_MODEL_SATURATION_PERCENT


def _srgb_channel_to_linear(channel: int) -> float:
    x = max(0, min(255, int(channel))) / 255.0
    if x <= 0.04045:
        return x / 12.92
    return ((x + 0.055) / 1.055) ** 2.4


def _linear_to_srgb_channel(value: float) -> int:
    clamped = max(0.0, min(1.0, float(value)))
    encoded = (
        12.92 * clamped
        if clamped <= 0.0031308
        else 1.055 * (clamped ** (1.0 / 2.4)) - 0.055
    )
    return max(0, min(255, int(round(encoded * 255.0))))


def adjust_hex_saturation(
    color: str,
    saturation_percent: int | float = DEFAULT_MODEL_SATURATION_PERCENT,
) -> str:
    """Blend a #RRGGBB color toward Rec. 709 luminance gray in linear light.

    At 100%, returns the normalized hex color unchanged. Achromatic colors
    (white, silver, gray, black) where R == G == B stay bit-for-bit unchanged.
    """
    cleaned = normalize_hex_color(color)
    if cleaned is None:
        return str(color)
    pct = normalize_model_saturation_percent(saturation_percent)
    if pct >= MAX_MODEL_SATURATION_PERCENT:
        return cleaned
    red = int(cleaned[1:3], 16)
    green = int(cleaned[3:5], 16)
    blue = int(cleaned[5:7], 16)
    if red == green == blue:
        return cleaned
    lin_r = _srgb_channel_to_linear(red)
    lin_g = _srgb_channel_to_linear(green)
    lin_b = _srgb_channel_to_linear(blue)
    luminance = 0.2126 * lin_r + 0.7152 * lin_g + 0.0722 * lin_b
    factor = pct / 100.0
    out_r = _linear_to_srgb_channel(luminance + (lin_r - luminance) * factor)
    out_g = _linear_to_srgb_channel(luminance + (lin_g - luminance) * factor)
    out_b = _linear_to_srgb_channel(luminance + (lin_b - luminance) * factor)
    return f"#{out_r:02X}{out_g:02X}{out_b:02X}"


def _clean_match_patterns(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        items = [part.strip() for part in value.split(",")]
    elif isinstance(value, (list, tuple)):
        items = [item.strip() for item in value if isinstance(item, str)]
    else:
        return ()
    seen: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.append(item)
    return tuple(seen)


def _slugify_family_id(name: str) -> str:
    slug = re.sub(r"[^a-z0-9_-]+", "-", name.strip().casefold()).strip("-")
    return slug or "custom"


@dataclass(frozen=True)
class ModelColorFamily:
    """A configured model family with match patterns and LED palette."""

    family_id: str
    name: str
    matches: tuple[str, ...]
    palette: tuple[str, ...]

    def matches_model(self, model: str | None) -> bool:
        """Return whether a raw model identifier belongs to this family."""
        if not isinstance(model, str):
            return False
        raw = model.strip().casefold()
        if not raw:
            return False
        short = raw.rsplit("/", 1)[-1]
        for pattern in self.matches:
            candidate = pattern.strip().casefold()
            if not candidate:
                continue
            if any(char in candidate for char in "*?["):
                if fnmatch.fnmatchcase(raw, candidate) or fnmatch.fnmatchcase(short, candidate):
                    return True
                continue
            if raw == candidate or short == candidate:
                return True
            if re.search(rf"(?<![a-z0-9]){re.escape(candidate)}(?![a-z0-9])", raw) is not None:
                return True
        return False

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.family_id,
            "name": self.name,
            "matches": list(self.matches),
            "palette": list(self.palette),
        }

    @classmethod
    def from_dict(
        cls,
        data: object,
        *,
        fallback_id: str | None = None,
    ) -> "ModelColorFamily | None":
        if not isinstance(data, dict):
            return None
        raw_id = data.get("id")
        if not isinstance(raw_id, str) or not raw_id.strip():
            raw_id = fallback_id
        raw_name = data.get("name")
        name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else ""
        family_id = (
            _slugify_family_id(raw_id)
            if isinstance(raw_id, str) and raw_id.strip()
            else _slugify_family_id(name)
        )
        if not family_id or family_id == FALLBACK_MODEL_FAMILY_ID:
            return None
        if not name:
            name = family_id.replace("-", " ").replace("_", " ").title()
        matches = _clean_match_patterns(data.get("matches"))
        palette = normalize_palette(data.get("palette"))
        if not matches or not palette:
            return None
        return cls(
            family_id=family_id,
            name=name,
            matches=matches,
            palette=palette,
        )


def default_model_color_families() -> tuple[ModelColorFamily, ...]:
    """Return the built-in model families and brand-aligned LED palettes."""
    return (
        ModelColorFamily(
            family_id="grok",
            name="Grok / xAI",
            matches=("grok", "grok-*", "xai"),
            palette=("#FFFFFF", "#C8C8C8"),
        ),
        ModelColorFamily(
            family_id="claude",
            name="Claude / Anthropic",
            matches=("claude", "claude-*", "anthropic", "sonnet", "opus", "haiku"),
            palette=("#D97757", "#FAF9F5"),
        ),
        ModelColorFamily(
            family_id="gemini",
            name="Gemini / Google",
            matches=("gemini", "gemini-*"),
            palette=("#3186FF", "#FC413D", "#FBBC04", "#00B95C"),
        ),
        ModelColorFamily(
            family_id="openai",
            name="GPT / OpenAI",
            matches=("gpt", "gpt-*", "o1", "o3", "o4", "chatgpt", "openai", "codex"),
            palette=("#FFFFFF", "#D0D0D0"),
        ),
    )


@dataclass(frozen=True)
class ModelColorSettings:
    """User-configurable settings for model-colored working LED lights."""

    enabled: bool = True
    cycle_seconds: float = DEFAULT_MODEL_CYCLE_SECONDS
    band_leds: int = DEFAULT_MODEL_BAND_LEDS
    fallback: tuple[str, ...] = DEFAULT_FALLBACK_PALETTE
    families: tuple[ModelColorFamily, ...] = field(default_factory=default_model_color_families)
    blank_leds: int = DEFAULT_MODEL_BLANK_LEDS
    saturation_percent: int = DEFAULT_MODEL_SATURATION_PERCENT

    def fallback_family(self) -> ModelColorFamily:
        return ModelColorFamily(
            family_id=FALLBACK_MODEL_FAMILY_ID,
            name=FALLBACK_MODEL_FAMILY_NAME,
            matches=(),
            palette=self.fallback or DEFAULT_FALLBACK_PALETTE,
        )

    def resolve_family(self, model: str | None) -> ModelColorFamily:
        for family in self.families:
            if family.matches_model(model):
                return family
        return self.fallback_family()

    def working_families(self, statuses: Iterable[AgentStatus]) -> tuple[ModelColorFamily, ...]:
        """Return unique active working model families in stable config order."""
        matched_ids: set[str] = set()
        for status in statuses:
            if status.stale or status.mode not in WORKING_MODES:
                continue
            matched_ids.add(self.resolve_family(status.model).family_id)
        if not matched_ids:
            return ()
        ordered = [family for family in self.families if family.family_id in matched_ids]
        if FALLBACK_MODEL_FAMILY_ID in matched_ids:
            ordered.append(self.fallback_family())
        return tuple(ordered)

    def to_dict(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "cycle_seconds": self.cycle_seconds,
            "band_leds": self.band_leds,
            "blank_leds": self.blank_leds,
            "saturation_percent": self.saturation_percent,
            "fallback": list(self.fallback),
            "families": [family.to_dict() for family in self.families],
        }

    @classmethod
    def from_dict(cls, data: object) -> "ModelColorSettings":
        if not isinstance(data, dict):
            return cls()
        raw_enabled = data.get("enabled")
        enabled = raw_enabled if isinstance(raw_enabled, bool) else True
        cycle_seconds = normalize_model_cycle_seconds(data.get("cycle_seconds"))
        band_leds = normalize_model_band_leds(data.get("band_leds"))
        blank_leds = normalize_model_blank_leds(data.get("blank_leds"))
        saturation_percent = normalize_model_saturation_percent(
            data.get("saturation_percent")
        )
        fallback = normalize_palette(data.get("fallback")) or DEFAULT_FALLBACK_PALETTE

        if "families" not in data:
            families = default_model_color_families()
        else:
            families = _parse_families_setting(data.get("families"))

        return cls(
            enabled=enabled,
            cycle_seconds=cycle_seconds,
            band_leds=band_leds,
            blank_leds=blank_leds,
            saturation_percent=saturation_percent,
            fallback=fallback,
            families=families,
        )


def _parse_families_setting(raw_families: object) -> tuple[ModelColorFamily, ...]:
    parsed: list[ModelColorFamily] = []
    seen_ids: set[str] = set()
    if isinstance(raw_families, list):
        items = [(None, entry) for entry in raw_families]
    elif isinstance(raw_families, dict):
        items = [(key if isinstance(key, str) else None, entry) for key, entry in raw_families.items()]
    else:
        return default_model_color_families()

    for fallback_id, entry in items:
        family = ModelColorFamily.from_dict(entry, fallback_id=fallback_id)
        if family is None or family.family_id in seen_ids:
            continue
        seen_ids.add(family.family_id)
        parsed.append(family)
    return tuple(parsed)


def parse_model_colors_editor_input(
    *,
    enabled: bool,
    cycle_text: str,
    band_leds_text: str | int | None = None,
    blank_leds_text: str | int | None = None,
    saturation_percent: int | float | str | None = None,
    fallback_text: str,
    families_json: str,
) -> ModelColorSettings:
    """Strictly validate UI editor fields and return a ModelColorSettings value."""
    cycle_raw = str(cycle_text).strip()
    if not cycle_raw:
        cycle_seconds = DEFAULT_MODEL_CYCLE_SECONDS
    else:
        try:
            cycle_value = float(cycle_raw)
        except ValueError as exc:
            raise ValueError("Speed / cycle length must be a number in seconds.") from exc
        if not math.isfinite(cycle_value):
            raise ValueError("Speed / cycle length must be a finite number.")
        if not (MIN_MODEL_CYCLE_SECONDS <= cycle_value <= MAX_MODEL_CYCLE_SECONDS):
            raise ValueError(
                f"Speed / cycle length must be between {MIN_MODEL_CYCLE_SECONDS:g} and {MAX_MODEL_CYCLE_SECONDS:g} seconds."
            )
        cycle_seconds = cycle_value

    if band_leds_text is None:
        band_leds = DEFAULT_MODEL_BAND_LEDS
    elif isinstance(band_leds_text, bool):
        raise ValueError(
            f"Band length must be a whole number from {MIN_MODEL_BAND_LEDS} to {MAX_MODEL_BAND_LEDS} LEDs."
        )
    else:
        band_raw = str(band_leds_text).strip()
        if not band_raw:
            band_leds = DEFAULT_MODEL_BAND_LEDS
        elif re.fullmatch(r"[+-]?\d+", band_raw) is None:
            raise ValueError(
                f"Band length must be a whole number from {MIN_MODEL_BAND_LEDS} to {MAX_MODEL_BAND_LEDS} LEDs."
            )
        else:
            band_leds = normalize_model_band_leds(int(band_raw))

    if blank_leds_text is None:
        blank_leds = DEFAULT_MODEL_BLANK_LEDS
    elif isinstance(blank_leds_text, bool):
        raise ValueError(
            f"Blank gap must be a whole number from {MIN_MODEL_BLANK_LEDS} to {MAX_MODEL_BLANK_LEDS} LEDs."
        )
    else:
        blank_raw = str(blank_leds_text).strip()
        if not blank_raw:
            blank_leds = DEFAULT_MODEL_BLANK_LEDS
        elif re.fullmatch(r"[+-]?\d+", blank_raw) is None:
            raise ValueError(
                f"Blank gap must be a whole number from {MIN_MODEL_BLANK_LEDS} to {MAX_MODEL_BLANK_LEDS} LEDs."
            )
        else:
            blank_leds = normalize_model_blank_leds(int(blank_raw))

    if saturation_percent is None:
        saturation = DEFAULT_MODEL_SATURATION_PERCENT
    elif isinstance(saturation_percent, bool):
        raise ValueError(
            f"Color saturation must be between {MIN_MODEL_SATURATION_PERCENT}% and {MAX_MODEL_SATURATION_PERCENT}%."
        )
    elif isinstance(saturation_percent, (int, float)):
        sat_value = float(saturation_percent)
        if not math.isfinite(sat_value):
            raise ValueError("Color saturation must be a finite number.")
        saturation = normalize_model_saturation_percent(sat_value)
    else:
        sat_raw = str(saturation_percent).strip().rstrip("%").strip()
        if not sat_raw:
            saturation = DEFAULT_MODEL_SATURATION_PERCENT
        else:
            try:
                sat_value = float(sat_raw)
            except ValueError as exc:
                raise ValueError("Color saturation must be a percentage from 0 to 100.") from exc
            if not math.isfinite(sat_value):
                raise ValueError("Color saturation must be a finite number.")
            saturation = normalize_model_saturation_percent(sat_value)

    fallback_tokens = [part for part in re.split(r"[\s,]+", str(fallback_text).strip()) if part]
    if not fallback_tokens:
        raise ValueError("Fallback palette requires at least one #RRGGBB hex color.")
    fallback_colors: list[str] = []
    for token in fallback_tokens:
        color = normalize_hex_color(token)
        if color is None:
            raise ValueError(f"Invalid fallback hex color: {token}")
        fallback_colors.append(color)

    try:
        raw_families = json.loads(str(families_json) or "[]")
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid families JSON: {exc.msg}") from exc
    if not isinstance(raw_families, list):
        raise ValueError("Model families JSON must be an array of family objects.")

    families: list[ModelColorFamily] = []
    seen_ids: set[str] = set()
    for index, entry in enumerate(raw_families):
        if not isinstance(entry, dict):
            raise ValueError(f"Family #{index + 1} must be a JSON object.")
        raw_id = entry.get("id")
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise ValueError(f"Family #{index + 1} is missing a non-empty 'id'.")
        family_id = _slugify_family_id(raw_id)
        if family_id == FALLBACK_MODEL_FAMILY_ID:
            raise ValueError("Family id 'fallback' is reserved for the Fallback palette.")
        if family_id in seen_ids:
            raise ValueError(f"Duplicate family id: {family_id}")
        raw_name = entry.get("name")
        name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else family_id.title()
        matches = _clean_match_patterns(entry.get("matches"))
        if not matches:
            raise ValueError(f"Family '{family_id}' must include at least one match pattern.")
        raw_palette = entry.get("palette")
        if isinstance(raw_palette, str):
            palette_items = [part for part in re.split(r"[\s,]+", raw_palette.strip()) if part]
        elif isinstance(raw_palette, list):
            palette_items = raw_palette
        else:
            raise ValueError(f"Family '{family_id}' palette must be a list of #RRGGBB hex colors.")
        if not palette_items:
            raise ValueError(f"Family '{family_id}' must include at least one palette color.")
        palette: list[str] = []
        for raw_color in palette_items:
            color = normalize_hex_color(raw_color)
            if color is None:
                raise ValueError(f"Family '{family_id}' has invalid hex color: {raw_color!r}")
            palette.append(color)
        seen_ids.add(family_id)
        families.append(
            ModelColorFamily(
                family_id=family_id,
                name=name,
                matches=matches,
                palette=tuple(palette),
            )
        )

    return ModelColorSettings(
        enabled=bool(enabled),
        cycle_seconds=cycle_seconds,
        band_leds=band_leds,
        blank_leds=blank_leds,
        saturation_percent=saturation,
        fallback=tuple(fallback_colors),
        families=tuple(families),
    )


def clean_model_identifier(value: object) -> str | None:
    """Return a clean bounded model identifier string, or None."""
    if isinstance(value, dict):
        for key in _MODEL_DICT_VALUE_KEYS:
            nested = value.get(key)
            if isinstance(nested, str):
                value = nested
                break
        else:
            return None
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if any(ord(ch) < 32 or 127 <= ord(ch) <= 159 for ch in cleaned):
        return None
    try:
        if len(cleaned.encode("utf-8")) > MAX_MODEL_BYTES:
            return None
    except UnicodeError:
        return None
    return cleaned


def extract_model_from_payload(raw: object, *, _depth: int = 0) -> str | None:
    """Extract a model identifier from structured hook/log/transcript metadata."""
    if not isinstance(raw, dict) or _depth > 3:
        return None
    for key in _MODEL_DIRECT_KEYS:
        if key in raw:
            cleaned = clean_model_identifier(raw[key])
            if cleaned is not None:
                return cleaned
    for key in _MODEL_CONTAINER_KEYS:
        nested = raw.get(key)
        if isinstance(nested, dict):
            cleaned = extract_model_from_payload(nested, _depth=_depth + 1)
            if cleaned is not None:
                return cleaned
    return None


def model_from_transcript_file(
    path: Path,
    *,
    max_bytes: int = _TRANSCRIPT_TAIL_READ_SIZE,
) -> str | None:
    """Read the most recent model identifier from the tail of a regular JSONL transcript."""
    if not path.is_absolute():
        return None
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                return None
            offset = max(0, info.st_size - max_bytes)
            stream.seek(offset)
            data = stream.read(max_bytes)
        if offset:
            data = data.partition(b"\n")[2]
    except (OSError, ValueError):
        return None

    for raw_line in reversed(data.splitlines()):
        line = raw_line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except (ValueError, UnicodeError):
            continue
        if isinstance(row, dict):
            model = extract_model_from_payload(row)
            if model is not None:
                return model
    return None


def model_from_antigravity_transcript(transcript_path: object) -> str | None:
    """Resolve the active model from an Antigravity transcriptPath when available."""
    if not isinstance(transcript_path, str) or not transcript_path.strip():
        return None
    raw_path = transcript_path.strip()
    candidates: list[Path] = []
    direct = Path(raw_path)
    if direct.is_absolute():
        candidates.append(direct)

    normalized = raw_path.replace("\\", "/")
    if "/brain/" in normalized:
        prefix, _, rest = normalized.partition("/brain/")
        conv_id = rest.split("/", 1)[0]
        if prefix and conv_id:
            brain_dir = Path(prefix) / "brain" / conv_id
            candidates.append(brain_dir / ".system_generated" / "logs" / "transcript.jsonl")
            candidates.append(brain_dir / "transcript.jsonl")

    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen or not candidate.is_absolute():
            continue
        seen.add(candidate)
        model = model_from_transcript_file(candidate)
        if model is not None:
            return model
    return None


def _band_colors(
    palette: Sequence[str],
    *,
    band_leds: int = DEFAULT_MODEL_BAND_LEDS,
    max_leds: int = MAX_MODEL_BAND_LEDS,
) -> list[str]:
    """Map a palette onto a contiguous band of N LEDs.

    - Monochrome palette: repeat the single color N times.
    - N < len(palette): take the first N colors in palette order.
    - N == len(palette): use the palette 1:1 in order.
    - N > len(palette): spread the palette evenly across N contiguous slots.
    """
    colors = [color for color in palette if color] or list(DEFAULT_FALLBACK_PALETTE)
    band = normalize_model_band_leds(band_leds, max_leds=max_leds)
    if len(set(colors)) == 1:
        return [colors[0]] * band
    if band < len(colors):
        return list(colors[:band])
    if band == len(colors):
        return list(colors)
    return [colors[(index * len(colors)) // band] for index in range(band)]


def _eight_led_band_tokens(
    palette: Sequence[str],
    *,
    band_leds: int = DEFAULT_MODEL_BAND_LEDS,
    saturation_percent: int = DEFAULT_MODEL_SATURATION_PERCENT,
) -> list[str]:
    """Return positional color tokens for an 8-LED ring with trailing LEDs off.

    In LEDS.LED, a single hex color sets all LEDs while 2+ tokens assign by
    position and turn remaining LEDs off, so N=1 appends an explicit #000000.
    """
    band = [
        adjust_hex_saturation(token, saturation_percent)
        for token in _band_colors(palette, band_leds=band_leds, max_leds=MAX_MODEL_BAND_LEDS)
    ]
    if len(band) == 1:
        return [band[0], "#000000"]
    return band


def _two_led_pairs(
    palette: Sequence[str],
    *,
    band_leds: int = DEFAULT_MODEL_BAND_LEDS,
    saturation_percent: int = DEFAULT_MODEL_SATURATION_PERCENT,
) -> list[tuple[str, str]]:
    colors = [color for color in palette if color][:8] or list(DEFAULT_FALLBACK_PALETTE)
    band = normalize_model_band_leds(band_leds, max_leds=2)
    if band == 1 or len(set(colors)) == 1:
        pairs = [(colors[0], "#000000")]
    elif len(colors) == 2:
        pairs = [(colors[0], colors[1])]
    else:
        pairs = [
            (colors[index], colors[(index + 1) % len(colors)])
            for index in range(0, len(colors), 2)
        ]
    return [
        (
            adjust_hex_saturation(left, saturation_percent),
            adjust_hex_saturation(right, saturation_percent),
        )
        for left, right in pairs
    ]


def _single_family_eight_led_body(
    palette: Sequence[str],
    cycle_ms: int,
    *,
    band_leds: int = DEFAULT_MODEL_BAND_LEDS,
    saturation_percent: int = DEFAULT_MODEL_SATURATION_PERCENT,
) -> str:
    tokens = _eight_led_band_tokens(
        palette,
        band_leds=band_leds,
        saturation_percent=saturation_percent,
    )
    return "\n".join(
        [
            " ".join(tokens),
            f"roll {cycle_ms}ms linear",
            "repeat",
        ]
    )


def _multi_family_eight_led_body(
    families: Sequence[ModelColorFamily],
    cycle_ms: int,
    *,
    band_leds: int = DEFAULT_MODEL_BAND_LEDS,
    saturation_percent: int = DEFAULT_MODEL_SATURATION_PERCENT,
) -> str:
    target_band = normalize_model_band_leds(band_leds, max_leds=MAX_MODEL_BAND_LEDS)

    def render(
        items: Sequence[ModelColorFamily],
        *,
        include_off: bool,
        effective_band: int,
    ) -> str:
        lines: list[str] = []
        if include_off:
            off_ms = max(50, min(160, round(cycle_ms * 0.08)))
            fade_ms = max(50, min(160, round(cycle_ms * 0.08)))
            roll_ms = max(200, cycle_ms - off_ms - fade_ms)
        else:
            off_ms = 0
            fade_ms = 0
            roll_ms = max(200, cycle_ms)
        for family in items:
            tokens = _eight_led_band_tokens(
                family.palette,
                band_leds=effective_band,
                saturation_percent=saturation_percent,
            )
            if include_off:
                lines.append(f"off {off_ms}ms cosine")
                lines.append(f"{' '.join(tokens)} {fade_ms}ms cosine")
            else:
                lines.append(" ".join(tokens))
            lines.append(f"roll {roll_ms}ms linear")
        lines.append("repeat")
        return "\n".join(lines)

    # Reserve room for a prepended `brightness N\n` line (up to 15 bytes, 1 line).
    max_body_bytes = MAX_LED_BYTES - 16
    max_body_lines = MAX_LED_LINES - 1

    variants: list[tuple[bool, int]] = []
    seen_variants: set[tuple[bool, int]] = set()
    for band_cap in (target_band, 4, 2, 1):
        if band_cap > target_band:
            continue
        for include_off in (True, False):
            pair = (include_off, band_cap)
            if pair not in seen_variants:
                seen_variants.add(pair)
                variants.append(pair)

    for limit in range(len(families), 0, -1):
        for include_off, effective_band in variants:
            candidate = render(
                families[:limit],
                include_off=include_off,
                effective_band=effective_band,
            )
            if (
                len(candidate.encode("utf-8")) <= max_body_bytes
                and len(candidate.splitlines()) <= max_body_lines
            ):
                return candidate
    return render(families[:1], include_off=False, effective_band=min(target_band, 2))


def _single_family_two_led_body(
    palette: Sequence[str],
    cycle_ms: int,
    *,
    band_leds: int = DEFAULT_MODEL_BAND_LEDS,
    saturation_percent: int = DEFAULT_MODEL_SATURATION_PERCENT,
) -> str:
    pairs = _two_led_pairs(
        palette,
        band_leds=band_leds,
        saturation_percent=saturation_percent,
    )
    roll_ms = max(80, cycle_ms // len(pairs))
    lines: list[str] = []
    for left, right in pairs:
        lines.append(f"{left} {right}")
        lines.append(f"roll {roll_ms}ms linear")
    lines.append("repeat")
    return "\n".join(lines)


def _multi_family_two_led_body(
    families: Sequence[ModelColorFamily],
    cycle_ms: int,
    *,
    band_leds: int = DEFAULT_MODEL_BAND_LEDS,
    saturation_percent: int = DEFAULT_MODEL_SATURATION_PERCENT,
) -> str:
    def render(
        items: Sequence[ModelColorFamily],
        *,
        include_off: bool,
        max_pairs: int,
    ) -> str:
        lines: list[str] = []
        if include_off:
            off_ms = max(50, min(160, round(cycle_ms * 0.08)))
            fade_ms = max(50, min(160, round(cycle_ms * 0.08)))
            switch_ms = 20
        else:
            off_ms = 0
            fade_ms = 0
            switch_ms = 0
        for family in items:
            pairs = _two_led_pairs(
                family.palette,
                band_leds=band_leds,
                saturation_percent=saturation_percent,
            )[:max_pairs]
            if include_off:
                lines.append(f"off {off_ms}ms cosine")
                total_roll_ms = max(
                    80 * len(pairs),
                    cycle_ms - off_ms - fade_ms - switch_ms * (len(pairs) - 1),
                )
                base_roll = total_roll_ms // len(pairs)
                remainder = total_roll_ms - base_roll * len(pairs)
                for idx, (left, right) in enumerate(pairs):
                    if idx == 0:
                        lines.append(f"{left} {right} {fade_ms}ms cosine")
                    else:
                        lines.append(f"{left} {right} {switch_ms}ms none")
                    pair_roll = base_roll + (remainder if idx == 0 else 0)
                    lines.append(f"roll {pair_roll}ms linear")
            else:
                roll_ms = max(80, cycle_ms // len(pairs))
                for left, right in pairs:
                    lines.append(f"{left} {right}")
                    lines.append(f"roll {roll_ms}ms linear")
        lines.append("repeat")
        return "\n".join(lines)

    max_body_bytes = MAX_LED_BYTES - 16
    max_body_lines = MAX_LED_LINES - 1

    for limit in range(len(families), 0, -1):
        for include_off, max_pairs in (
            (True, 4),
            (True, 2),
            (True, 1),
            (False, 2),
            (False, 1),
        ):
            candidate = render(families[:limit], include_off=include_off, max_pairs=max_pairs)
            if (
                len(candidate.encode("utf-8")) <= max_body_bytes
                and len(candidate.splitlines()) <= max_body_lines
            ):
                return candidate
    return render(families[:1], include_off=False, max_pairs=1)


def _format_led_ms(ms: int) -> str:
    """Format an LEDS.LED duration cleanly within firmware limits [1, 65535] ms."""
    clamped = max(1, min(65535, int(ms)))
    if clamped % 1000 == 0:
        return f"{clamped // 1000}s"
    if clamped % 100 == 0:
        seconds_str = f"{clamped / 1000:.1f}s"
        ms_str = f"{clamped}ms"
        if len(seconds_str) < len(ms_str):
            return seconds_str
    return f"{clamped}ms"


def _split_off_lines(ms: int) -> list[str]:
    """Split a dark pause into valid <=65535 ms `off` lines."""
    lines: list[str] = []
    remaining = max(17, int(ms))
    while remaining > 0:
        chunk = min(65000, remaining) if remaining > 65535 else remaining
        lines.append(f"off {_format_led_ms(chunk)}")
        remaining -= chunk
    return lines


def _gap_band_for_device(
    palette: Sequence[str],
    *,
    band_leds: int,
    led_count: int,
    saturation_percent: int,
) -> list[str]:
    colors = [color for color in palette if color] or list(DEFAULT_FALLBACK_PALETTE)
    if led_count == 2:
        if band_leds <= 1:
            band = [colors[0]]
        elif len(set(colors)) == 1:
            band = [colors[0], colors[0]]
        elif len(colors) == 2:
            band = [colors[0], colors[1]]
        else:
            limit = min(len(colors), max(2, band_leds), 4)
            band = list(colors[:limit])
    else:
        band = _band_colors(colors, band_leds=band_leds, max_leds=MAX_MODEL_BAND_LEDS)
    return [adjust_hex_saturation(color, saturation_percent) for color in band]


def _build_traveling_ribbon(
    bands: Sequence[Sequence[str]],
    blank_leds: int,
    *,
    led_count: int,
) -> tuple[list[str], list[int]]:
    """Build a repeating color ribbon + family-id map separated by ``blank_leds`` dark LEDs.

    Moving left-to-right displays ``ribbon[(led - step) % len(ribbon)]``.
    When ``blank_leds >= led_count`` (so an all-dark frame exists), trailing families are
    placed in reverse order after ``bands[0]`` so entering LED 0 from dark yields config
    order ``F0 -> F1 -> ... -> F_{K-1}``. When ``blank_leds < led_count``, any prefix of
    families whose start lands inside the initial ``[0, led_count - 1]`` window appears
    left-to-right first, with remaining families ordered to enter LED 0 in config order.
    """
    if len(bands) == 1:
        band = list(bands[0])
        return (
            band + ["#000000"] * blank_leds,
            [0] * len(band) + [-1] * blank_leds,
        )

    if blank_leds >= led_count:
        ribbon: list[str] = list(bands[0])
        ids: list[int] = [0] * len(bands[0])
        for fam_idx in range(len(bands) - 1, 0, -1):
            band = bands[fam_idx]
            ribbon.extend(["#000000"] * blank_leds)
            ids.extend([-1] * blank_leds)
            ribbon.extend(band)
            ids.extend([fam_idx] * len(band))
        ribbon.extend(["#000000"] * blank_leds)
        ids.extend([-1] * blank_leds)
        return ribbon, ids

    ribbon = []
    ids = []
    offset = 0
    split_idx = len(bands)
    for fam_idx, band in enumerate(bands):
        if offset >= led_count:
            split_idx = fam_idx
            break
        ribbon.extend(band)
        ids.extend([fam_idx] * len(band))
        ribbon.extend(["#000000"] * blank_leds)
        ids.extend([-1] * blank_leds)
        offset += len(band) + blank_leds
    for fam_idx in range(len(bands) - 1, split_idx - 1, -1):
        band = bands[fam_idx]
        ribbon.extend(band)
        ids.extend([fam_idx] * len(band))
        ribbon.extend(["#000000"] * blank_leds)
        ids.extend([-1] * blank_leds)
    return ribbon, ids


def _encode_positional_frame(frame: Sequence[str]) -> str:
    """Return the shortest positional frame initializer (without timing) for ``frame``."""
    if all(color == "#000000" for color in frame):
        return "off"
    if len(set(frame)) == 1:
        return frame[0]
    last_lit = max(idx for idx, color in enumerate(frame) if color != "#000000")
    tokens = list(frame[: last_lit + 1])
    if len(tokens) == 1:
        tokens.append("#000000")
    return " ".join(tokens)


def _encode_linear_step(
    prev: Sequence[str],
    curr: Sequence[str],
    dur_ms: int,
    *,
    delay_ms: int = 0,
) -> str:
    """Encode a single step transition with explicit ``linear`` easing (or hold if unchanged)."""
    dur_str = _format_led_ms(dur_ms)
    delay_str = _format_led_ms(delay_ms) if delay_ms > 0 else ""
    hold_timing = " ".join(part for part in (dur_str, delay_str) if part)
    timing = " ".join(part for part in (dur_str, "linear", delay_str) if part)

    if all(color == "#000000" for color in curr):
        if all(color == "#000000" for color in prev):
            return f"off {hold_timing}"
        return f"off {timing}"

    candidates: list[str] = []
    if len(set(curr)) == 1:
        candidates.append(f"{curr[0]} {timing}")
    candidates.append(f"{_encode_positional_frame(curr)} {timing}")

    diffs = [
        f"{idx}:{color}"
        for idx, (old, color) in enumerate(zip(prev, curr))
        if old != color
    ]
    if diffs:
        candidates.append(" ".join(diffs) + f" {timing}")
    else:
        candidates.append(f"0:{curr[0]} {hold_timing}")

    lit_tokens = [f"{idx}:{color}" for idx, color in enumerate(curr) if color != "#000000"]
    candidates.append(f"off {timing};" + " ".join(lit_tokens) + f" {timing}")
    return min(candidates, key=len)


def _try_exact_roll_gap(
    ribbon: Sequence[str],
    *,
    led_count: int,
    per_led_ms: float,
    max_body_bytes: int,
    max_body_lines: int,
) -> str | None:
    """Tier 1: Use native firmware ``roll ... linear`` when ``len(ribbon)`` divides ``led_count``."""
    period = len(ribbon)
    if period <= 0 or led_count % period != 0:
        return None
    roll_ms = max(17, int(round(led_count * per_led_ms)))
    if roll_ms > 65535:
        return None
    tiled = (list(ribbon) * (led_count // period))[:led_count]
    candidate = "\n".join(
        [
            _encode_positional_frame(tiled),
            f"roll {_format_led_ms(roll_ms)} linear",
            "repeat",
        ]
    )
    if (
        len(candidate.encode("utf-8")) <= max_body_bytes
        and len(candidate.splitlines()) <= max_body_lines
    ):
        return candidate
    return None


def _try_exact_stagger_gap(
    ribbon: Sequence[str],
    *,
    led_count: int,
    per_led_ms: float,
    first_band_len: int,
    family_count: int,
    max_body_bytes: int,
    max_body_lines: int,
    require_full_coverage: bool = True,
) -> str | None:
    """Tier 2: Exact 1-LED staggered ``linear`` ribbon partitioned via dynamic programming."""
    period = len(ribbon)
    if period <= 0 or per_led_ms > 65535:
        return None
    ribbon_edges = sum(1 for idx in range(period) if ribbon[idx] != ribbon[(idx - 1) % period])
    if ribbon_edges == 0 or ribbon_edges * led_count > 56:
        return None

    has_dark = any(
        all(ribbon[(led - s) % period] == "#000000" for led in range(led_count))
        for s in range(period)
    )
    if has_dark:
        cand_starts = [(-first_band_len) % period]
    elif family_count >= 2:
        cand_starts = [0]
    else:
        cand_starts = list(range(min(period, 8)))

    def encode_chunk(
        start: int,
        u: int,
        v: int,
        *,
        force_full_first: bool,
    ) -> list[str] | None:
        span = v - u
        t_start = round(u * per_led_ms)
        t_end = round(v * per_led_ms)
        total_ms = max(17, t_end - t_start)
        if span == 1:
            if total_ms > 65535:
                return None
            prev = [ribbon[(led - (start + u)) % period] for led in range(led_count)]
            curr = [ribbon[(led - (start + v)) % period] for led in range(led_count)]
            if force_full_first:
                return [f"{_encode_positional_frame(curr)} {_format_led_ms(total_ms)} linear"]
            return [_encode_linear_step(prev, curr, total_ms)]

        by_delay: dict[int, list[tuple[int, str]]] = {}
        unchanged: list[int] = []
        for led in range(led_count):
            seq = [ribbon[(led - (start + u + step)) % period] for step in range(span + 1)]
            changes = [step for step in range(span) if seq[step] != seq[step + 1]]
            if len(changes) > 1:
                return None
            if len(changes) == 1:
                delay_step = changes[0]
                by_delay.setdefault(delay_step, []).append((led, seq[delay_step + 1]))
            else:
                unchanged.append(led)

        if not by_delay:
            if all(ribbon[(led - (start + v)) % period] == "#000000" for led in range(led_count)):
                return _split_off_lines(total_ms)
            if total_ms > 65535:
                return None
            return [f"0:{ribbon[(0 - (start + v)) % period]} {_format_led_ms(total_ms)}"]

        if total_ms > 65535:
            return None

        segs: list[str] = []
        max_end = 0
        for delay_step in sorted(by_delay):
            d_t0 = round((u + delay_step) * per_led_ms)
            d_t1 = round((u + delay_step + 1) * per_led_ms)
            dur = max(17, d_t1 - d_t0)
            delay = d_t0 - t_start
            if dur + delay > 65535:
                return None
            max_end = max(max_end, delay + dur)
            items = " ".join(f"{led}:{color}" for led, color in by_delay[delay_step])
            if delay == 0:
                segs.append(f"{items} {_format_led_ms(dur)} linear")
            else:
                segs.append(f"{items} {_format_led_ms(dur)} linear {_format_led_ms(delay)}")

        if max_end < total_ms:
            if not unchanged:
                return None
            hold_led = unchanged[0]
            hold_color = ribbon[(hold_led - (start + v)) % period]
            segs.append(f"{hold_led}:{hold_color} {_format_led_ms(total_ms)}")

        line = ";".join(segs)
        if force_full_first:
            if 0 in by_delay and max_end >= total_ms:
                d0_dur = max(17, round((u + 1) * per_led_ms) - t_start)
                frame1 = [ribbon[(led - (start + u + 1)) % period] for led in range(led_count)]
                later = {
                    led
                    for d_step, entries in by_delay.items()
                    if d_step > 0
                    for led, _ in entries
                }
                f1_trim = [
                    "#000000" if led in later else frame1[led]
                    for led in range(led_count)
                ]
                base = (
                    f"off {_format_led_ms(d0_dur)} linear"
                    if all(color == "#000000" for color in f1_trim)
                    else f"{_encode_positional_frame(f1_trim)} {_format_led_ms(d0_dur)} linear"
                )
                return [";".join([base] + segs[1:])]
            return None

        if 0 in by_delay and len(by_delay[0]) >= 3 and max_end >= total_ms:
            d0_dur = max(17, round((u + 1) * per_led_ms) - t_start)
            frame1 = [ribbon[(led - (start + u + 1)) % period] for led in range(led_count)]
            later = {
                led
                for d_step, entries in by_delay.items()
                if d_step > 0
                for led, _ in entries
            }
            f1_trim = [
                "#000000" if led in later else frame1[led]
                for led in range(led_count)
            ]
            base = (
                f"off {_format_led_ms(d0_dur)} linear"
                if all(color == "#000000" for color in f1_trim)
                else f"{_encode_positional_frame(f1_trim)} {_format_led_ms(d0_dur)} linear"
            )
            alt = ";".join([base] + segs[1:])
            if len(alt) < len(line):
                line = alt
        return [line]

    best: tuple[tuple[bool, int, int], str] | None = None
    for start in cand_starts:
        frames_all = [
            [ribbon[(led - (start + s)) % period] for led in range(led_count)]
            for s in range(period + 1)
        ]
        is_dark = [all(color == "#000000" for color in frame) for frame in frames_all]
        nodes = (
            [0]
            + [
                s
                for s in range(1, period)
                if not (is_dark[s] and is_dark[s - 1] and is_dark[s + 1])
            ]
            + [period]
        )
        node_count = len(nodes)
        for omit_init in ((False, True) if is_dark[0] else (False,)):
            init_line = None if omit_init else _encode_positional_frame(frames_all[0])
            init_cost = 0 if omit_init else len(init_line) + 1
            max_anim_lines = max_body_lines - (1 if omit_init else 2)
            if max_anim_lines < 1:
                continue
            edges: list[list[tuple[int, list[str]]]] = [[] for _ in range(node_count)]
            for ui in range(node_count - 1):
                u = nodes[ui]
                changes = [0] * led_count
                prev_c = frames_all[u]
                last_step = u
                for vi in range(ui + 1, node_count):
                    v = nodes[vi]
                    exceeded = False
                    for step in range(last_step + 1, v + 1):
                        curr_c = frames_all[step]
                        for led in range(led_count):
                            if curr_c[led] != prev_c[led]:
                                changes[led] += 1
                                if changes[led] > 1:
                                    exceeded = True
                                    break
                        if exceeded:
                            break
                        prev_c = curr_c
                    if exceeded:
                        break
                    last_step = v
                    encoded = encode_chunk(start, u, v, force_full_first=(omit_init and u == 0))
                    if encoded is not None:
                        edges[ui].append((vi, encoded))

            dp: list[list[tuple[int, int, list[str]] | None]] = [
                [None] * (max_anim_lines + 1) for _ in range(node_count)
            ]
            dp[0][0] = (0, -1, [])
            for ui in range(node_count - 1):
                for line_idx in range(max_anim_lines):
                    state = dp[ui][line_idx]
                    if state is None:
                        continue
                    base_bytes = state[0]
                    if init_cost + base_bytes + 6 > max_body_bytes:
                        continue
                    for vi, chunk_lines in edges[ui]:
                        next_lines = line_idx + len(chunk_lines)
                        if next_lines > max_anim_lines:
                            continue
                        next_bytes = base_bytes + sum(len(item) + 1 for item in chunk_lines)
                        if init_cost + next_bytes + 6 > max_body_bytes:
                            continue
                        existing = dp[vi][next_lines]
                        if existing is None or next_bytes < existing[0]:
                            dp[vi][next_lines] = (next_bytes, ui, chunk_lines)

            for line_idx in range(1, max_anim_lines + 1):
                final_state = dp[node_count - 1][line_idx]
                if final_state is None:
                    continue
                total_bytes = init_cost + final_state[0] + 6
                total_lines = line_idx + (1 if omit_init else 2)
                if total_bytes <= max_body_bytes and total_lines <= max_body_lines:
                    key = (omit_init, total_bytes, total_lines)
                    if best is None or key < best[0]:
                        chosen: list[str] = []
                        cu, cl = node_count - 1, line_idx
                        while cu > 0:
                            entry = dp[cu][cl]
                            assert entry is not None
                            _, pu, chunk_lines = entry
                            chosen.extend(reversed(chunk_lines))
                            cu, cl = pu, cl - len(chunk_lines)
                        chosen.reverse()
                        prefix = [init_line] if init_line is not None else []
                        prog = "\n".join([*prefix, *chosen, "repeat"])
                        best = (key, prog)
    return best[1] if best is not None else None


def _try_ring_roll_gap(
    families: Sequence[ModelColorFamily],
    *,
    led_count: int,
    band_leds: int,
    blank_leds: int,
    per_led_ms: float,
    saturation_percent: int,
    max_body_bytes: int,
    max_body_lines: int,
) -> str | None:
    """Tier 3: Smooth multi-family ``roll ... linear`` ring packing on 8-LED devices."""
    if led_count != 8 or blank_leds >= led_count or len(families) < 2:
        return None
    roll_ms = max(17, int(round(led_count * per_led_ms)))
    if roll_ms > 65535:
        return None
    valid_bands = [
        b_cand
        for b_cand in range(band_leds, 0, -1)
        if led_count % (b_cand + blank_leds) == 0
    ]
    if not valid_bands:
        return None
    b_ring = valid_bands[0]
    slot_len = b_ring + blank_leds
    slots = led_count // slot_len
    k = len(families)
    if slots == 1:
        turn_options: tuple[list[tuple[ModelColorFamily, ...]], ...] = (
            [(fam,) for fam in families],
        )
    elif k % slots == 0:
        turn_options = (
            [tuple(families[i : i + slots]) for i in range(0, k, slots)],
        )
    else:
        turn_options = (
            [tuple(families[(i + j) % k] for j in range(slots)) for i in range(k)],
            [tuple(families[(i + j) % k] for j in range(slots)) for i in range(0, k, slots)],
        )

    for turns in turn_options:
        lines: list[str] = []
        for grp in turns:
            ring: list[str] = []
            for fam in grp:
                ring.extend(
                    _gap_band_for_device(
                        fam.palette,
                        band_leds=b_ring,
                        led_count=led_count,
                        saturation_percent=saturation_percent,
                    )
                )
                ring.extend(["#000000"] * blank_leds)
            lines.append(_encode_positional_frame(ring))
            lines.append(f"roll {_format_led_ms(roll_ms)} linear")
        lines.append("repeat")
        candidate = "\n".join(lines)
        if (
            len(candidate.encode("utf-8")) <= max_body_bytes
            and len(candidate.splitlines()) <= max_body_lines
        ):
            return candidate
    return None


def _try_strided_linear_gap(
    ribbon: Sequence[str],
    family_ids: Sequence[int],
    *,
    led_count: int,
    per_led_ms: float,
    stride: int,
    first_band_len: int,
    family_count: int,
    max_body_bytes: int,
    max_body_lines: int,
    require_full_coverage: bool = True,
) -> str | None:
    """Tier 4: Coarser-step ``linear`` ribbon that keeps traveling spacing and config order."""
    period = len(ribbon)
    if period <= 0:
        return None
    has_dark = any(
        all(ribbon[(led - s) % period] == "#000000" for led in range(led_count))
        for s in range(period)
    )
    if has_dark:
        cand_starts = [(-first_band_len) % period]
    elif family_count >= 2:
        cand_starts = [0]
    else:
        cand_starts = list(range(min(period, stride)))

    best: tuple[tuple[bool, int, int], str] | None = None
    for start in cand_starts:
        steps = [0]
        cur = 0
        while cur < period:
            curr_frame = [ribbon[(led - (start + cur)) % period] for led in range(led_count)]
            if all(color == "#000000" for color in curr_frame):
                nxt = cur
                while nxt < period and all(
                    ribbon[(led - (start + nxt + 1)) % period] == "#000000"
                    for led in range(led_count)
                ):
                    nxt += 1
                if nxt > cur:
                    steps.append(nxt)
                    cur = nxt
                    continue
            nxt = min(period, cur + stride)
            for probe in range(cur + 1, nxt + 1):
                if all(
                    ribbon[(led - (start + probe)) % period] == "#000000"
                    for led in range(led_count)
                ):
                    nxt = probe
                    break
            steps.append(nxt)
            cur = nxt

        first_seen: dict[int, int] = {}
        for s in steps:
            for led in range(led_count):
                fid = family_ids[(led - (start + s)) % period]
                if fid >= 0 and fid not in first_seen:
                    first_seen[fid] = len(first_seen)
        if len(first_seen) != family_count:
            continue
        if [first_seen[fid] for fid in range(family_count)] != list(range(family_count)):
            continue
        if require_full_coverage and not all(
            any(ribbon[(led - (start + s)) % period] != "#000000" for s in steps)
            for led in range(led_count)
        ):
            continue

        frames = [
            [ribbon[(led - (start + s)) % period] for led in range(led_count)]
            for s in steps
        ]
        omit_options = (
            (False, True)
            if all(color == "#000000" for color in frames[0])
            else (False,)
        )
        for omit_init in omit_options:
            lines: list[str] = [] if omit_init else [_encode_positional_frame(frames[0])]
            ok = True
            idx = 1
            while idx < len(steps):
                prev_f = frames[idx - 1]
                curr_f = frames[idx]
                dur_ms = max(
                    17,
                    round(steps[idx] * per_led_ms) - round(steps[idx - 1] * per_led_ms),
                )
                if (
                    all(color == "#000000" for color in prev_f)
                    and all(color == "#000000" for color in curr_f)
                ):
                    if idx + 1 < len(steps):
                        nxt_dur = max(
                            17,
                            round(steps[idx + 1] * per_led_ms) - round(steps[idx] * per_led_ms),
                        )
                        if dur_ms + nxt_dur <= 65535:
                            lines.append(
                                _encode_linear_step(
                                    curr_f,
                                    frames[idx + 1],
                                    nxt_dur,
                                    delay_ms=dur_ms,
                                )
                            )
                            idx += 2
                            continue
                    lines.extend(_split_off_lines(dur_ms))
                    idx += 1
                    continue
                if dur_ms > 65535:
                    ok = False
                    break
                if omit_init and not lines:
                    lines.append(f"{_encode_positional_frame(curr_f)} {_format_led_ms(dur_ms)} linear")
                else:
                    lines.append(_encode_linear_step(prev_f, curr_f, dur_ms))
                idx += 1
            if not ok:
                continue
            lines.append("repeat")
            candidate = "\n".join(lines)
            nb = len(candidate.encode("utf-8"))
            nl = len(candidate.splitlines())
            if nb <= max_body_bytes and nl <= max_body_lines:
                key = (omit_init, nb, nl)
                if best is None or key < best[0]:
                    best = (key, candidate)
    return best[1] if best is not None else None


def _gap_model_body(
    families: Sequence[ModelColorFamily],
    *,
    led_count: int,
    cycle_ms: int,
    band_leds: int,
    blank_leds: int,
    saturation_percent: int,
) -> str:
    """Build a smooth traveling-gap program within 512 bytes / 20 lines."""
    # Reserve room for a prepended `brightness N\n` line (up to 15 bytes, 1 line).
    max_body_bytes = MAX_LED_BYTES - 16
    max_body_lines = MAX_LED_LINES - 1
    per_led_ms = cycle_ms / 8.0

    band_caps: list[int] = []
    for cap in (band_leds, 4, 3, 2, 1):
        if cap <= band_leds and cap not in band_caps:
            band_caps.append(cap)

    for require_full_coverage in (True, False):
        for limit in range(len(families), 0, -1):
            subset = families[:limit]
            for cap in band_caps:
                bands = [
                    _gap_band_for_device(
                        family.palette,
                        band_leds=cap,
                        led_count=led_count,
                        saturation_percent=saturation_percent,
                    )
                    for family in subset
                ]
                ribbon, family_ids = _build_traveling_ribbon(
                    bands,
                    blank_leds,
                    led_count=led_count,
                )

                if require_full_coverage:
                    exact_roll = _try_exact_roll_gap(
                        ribbon,
                        led_count=led_count,
                        per_led_ms=per_led_ms,
                        max_body_bytes=max_body_bytes,
                        max_body_lines=max_body_lines,
                    )
                    if exact_roll is not None:
                        return exact_roll

                    exact_stagger = _try_exact_stagger_gap(
                        ribbon,
                        led_count=led_count,
                        per_led_ms=per_led_ms,
                        first_band_len=len(bands[0]),
                        family_count=len(subset),
                        max_body_bytes=max_body_bytes,
                        max_body_lines=max_body_lines,
                    )
                    if exact_stagger is not None:
                        return exact_stagger

                    ring_roll = _try_ring_roll_gap(
                        subset,
                        led_count=led_count,
                        band_leds=cap,
                        blank_leds=blank_leds,
                        per_led_ms=per_led_ms,
                        saturation_percent=saturation_percent,
                        max_body_bytes=max_body_bytes,
                        max_body_lines=max_body_lines,
                    )
                    if ring_roll is not None:
                        return ring_roll

                    strides: tuple[int, ...] = (2, 3, 4)
                else:
                    strides = (2, 3, 4, 6, 8)

                for stride in strides:
                    if require_full_coverage and not (
                        stride <= cap and (blank_leds >= led_count or stride <= blank_leds)
                    ):
                        continue
                    strided = _try_strided_linear_gap(
                        ribbon,
                        family_ids,
                        led_count=led_count,
                        per_led_ms=per_led_ms,
                        stride=stride,
                        first_band_len=len(bands[0]),
                        family_count=len(subset),
                        max_body_bytes=max_body_bytes,
                        max_body_lines=max_body_lines,
                        require_full_coverage=require_full_coverage,
                    )
                    if strided is not None:
                        return strided

    bands = [
        _gap_band_for_device(
            families[0].palette,
            band_leds=1,
            led_count=led_count,
            saturation_percent=saturation_percent,
        )
    ]
    ribbon, family_ids = _build_traveling_ribbon(bands, blank_leds, led_count=led_count)
    fallback = _try_strided_linear_gap(
        ribbon,
        family_ids,
        led_count=led_count,
        per_led_ms=per_led_ms,
        stride=2 if led_count == 2 else 4,
        first_band_len=len(bands[0]),
        family_count=1,
        max_body_bytes=max_body_bytes,
        max_body_lines=max_body_lines,
        require_full_coverage=False,
    )
    assert fallback is not None
    return fallback


def working_model_program(
    families: Sequence[ModelColorFamily],
    *,
    led_count: int = 8,
    cycle_seconds: float = DEFAULT_MODEL_CYCLE_SECONDS,
    band_leds: int = DEFAULT_MODEL_BAND_LEDS,
    blank_leds: int = DEFAULT_MODEL_BLANK_LEDS,
    saturation_percent: int = DEFAULT_MODEL_SATURATION_PERCENT,
    brightness: int | float = 255,
) -> str:
    """Build a hardware-valid LEDS.LED working program for 1+ model families."""
    from .led_status import apply_brightness

    count = 2 if int(led_count) == 2 else 8
    cycle_ms = max(
        500,
        min(
            30000,
            int(round(normalize_model_cycle_seconds(cycle_seconds) * 1000)),
        ),
    )
    band = normalize_model_band_leds(band_leds, max_leds=count)
    requested_band = normalize_model_band_leds(band_leds, max_leds=MAX_MODEL_BAND_LEDS)
    gap = normalize_model_blank_leds(blank_leds)
    saturation = normalize_model_saturation_percent(saturation_percent)

    unique_families: list[ModelColorFamily] = []
    seen_ids: set[str] = set()
    for family in families:
        if family.family_id in seen_ids:
            continue
        seen_ids.add(family.family_id)
        unique_families.append(family)
    if not unique_families:
        unique_families.append(
            ModelColorFamily(
                family_id=FALLBACK_MODEL_FAMILY_ID,
                name=FALLBACK_MODEL_FAMILY_NAME,
                matches=(),
                palette=DEFAULT_FALLBACK_PALETTE,
            )
        )

    if gap > 0:
        body = _gap_model_body(
            unique_families,
            led_count=count,
            cycle_ms=cycle_ms,
            band_leds=requested_band,
            blank_leds=gap,
            saturation_percent=saturation,
        )
    elif count == 2:
        if len(unique_families) == 1:
            body = _single_family_two_led_body(
                unique_families[0].palette,
                cycle_ms,
                band_leds=band,
                saturation_percent=saturation,
            )
        else:
            body = _multi_family_two_led_body(
                unique_families,
                cycle_ms,
                band_leds=band,
                saturation_percent=saturation,
            )
    elif len(unique_families) == 1:
        body = _single_family_eight_led_body(
            unique_families[0].palette,
            cycle_ms,
            band_leds=band,
            saturation_percent=saturation,
        )
    else:
        body = _multi_family_eight_led_body(
            unique_families,
            cycle_ms,
            band_leds=band,
            saturation_percent=saturation,
        )

    program = apply_brightness(body, brightness)
    try:
        validate_led_text(program)
    except DeviceWriteError as exc:
        raise DeviceWriteError(f"Generated working model program is invalid: {exc}") from exc
    return program
