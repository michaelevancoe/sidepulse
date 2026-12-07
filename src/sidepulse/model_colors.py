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
    "Band LEDs stay lit; Blank gap adds dark LEDs so a band exits fully before the next "
    "enters within each lap. Multiple active models may use coarser steps, shorter bands, "
    "or fewer trailing families to stay within the 512-byte / 20-line device limit."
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


def _sweep_band_for_device(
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
        band = _band_colors(colors, band_leds=band_leds, max_leds=8)
    return [adjust_hex_saturation(color, saturation_percent) for color in band]


def _sweep_frames(
    band: Sequence[str],
    led_count: int,
    *,
    stride: int = 1,
) -> list[list[str]]:
    """Return non-wrapping left-to-right frames from entry through full exit."""
    band_len = len(band)
    step = max(1, min(int(stride), band_len))
    positions = list(range(step - 1, led_count + band_len - 1, step))
    if not positions or positions[-1] < led_count + band_len - 1:
        positions.append(led_count + band_len - 1)
    frames: list[list[str]] = []
    for head in positions:
        frame = ["#000000"] * led_count
        start = head - band_len + 1
        for offset, color in enumerate(band):
            pos = start + offset
            if 0 <= pos < led_count:
                frame[pos] = color
        frames.append(frame)
    if any(color != "#000000" for color in frames[-1]):
        frames.append(["#000000"] * led_count)
    return frames


def _encode_sweep_frame(
    prev: Sequence[str],
    curr: Sequence[str],
    dur_str: str,
) -> str:
    if all(color == "#000000" for color in curr):
        return f"off {dur_str}"
    last_lit = max(idx for idx, color in enumerate(curr) if color != "#000000")
    pos_tokens = list(curr[: last_lit + 1])
    if len(pos_tokens) == 1:
        pos_tokens = [pos_tokens[0], "#000000"]
    opt_pos = " ".join(pos_tokens) + f" {dur_str}"
    diffs = [
        f"{idx}:{color}"
        for idx, (old, color) in enumerate(zip(prev, curr))
        if old != color
    ]
    if not diffs:
        return f"0:{curr[0]} {dur_str}"
    opt_idx = " ".join(diffs) + f" {dur_str}"
    return opt_idx if len(opt_idx) <= len(opt_pos) else opt_pos


def _render_family_gap_sweep(
    band: Sequence[str],
    *,
    led_count: int,
    cycle_ms: int,
    blank_leds: int,
    stride: int = 1,
    pack: bool = False,
    first_family: bool = True,
) -> list[str]:
    """Render one family's non-wrapping sweep + off blank stretch within cycle_ms."""
    frames = _sweep_frames(band, led_count, stride=stride)
    step_count = len(frames)
    visible_slots = led_count + len(band)
    total_slots = visible_slots + blank_leds
    target_blank_ms = max(20, round(cycle_ms * blank_leds / total_slots))
    target_visible_ms = max(step_count * 17, cycle_ms - target_blank_ms)
    step_ms = max(17, round(target_visible_ms / step_count))
    leading_off_ms = 17 if first_family else 0
    blank_ms = max(17, cycle_ms - step_ms * step_count - leading_off_ms)
    dur_str = _format_led_ms(step_ms)

    prev = ["#000000"] * led_count
    lines: list[str] = ["off"] if first_family else []
    idx = 0
    while idx < step_count:
        curr = frames[idx]
        if not pack or all(color == "#000000" for color in curr):
            lines.append(_encode_sweep_frame(prev, curr, dur_str))
            prev = list(curr)
            idx += 1
            continue
        first_diffs = [
            (led_idx, color)
            for led_idx, (old, color) in enumerate(zip(prev, curr))
            if old != color
        ]
        used_leds = {led_idx for led_idx, _ in first_diffs}
        segments = [(" ".join(f"{led_idx}:{color}" for led_idx, color in first_diffs), 0)]
        cur_prev = list(curr)
        nxt_idx = idx + 1
        while nxt_idx < step_count and not all(
            color == "#000000" for color in frames[nxt_idx]
        ):
            nxt = frames[nxt_idx]
            nxt_diffs = [
                (led_idx, color)
                for led_idx, (old, color) in enumerate(zip(cur_prev, nxt))
                if old != color
            ]
            nxt_leds = {led_idx for led_idx, _ in nxt_diffs}
            if nxt_leds & used_leds:
                break
            used_leds |= nxt_leds
            segments.append(
                (
                    " ".join(f"{led_idx}:{color}" for led_idx, color in nxt_diffs),
                    (nxt_idx - idx) * step_ms,
                )
            )
            cur_prev = list(nxt)
            nxt_idx += 1
        if len(segments) == 1:
            lines.append(_encode_sweep_frame(prev, curr, dur_str))
        else:
            lines.append(
                ";".join(
                    f"{tok} {dur_str}"
                    if delay == 0
                    else f"{tok} {dur_str} {_format_led_ms(delay)}"
                    for tok, delay in segments
                )
            )
        prev = cur_prev
        idx = nxt_idx

    lines.append(f"off {_format_led_ms(blank_ms)}")
    return lines


def _render_family_gap_staggered_single_pulse(
    palette: Sequence[str],
    *,
    led_count: int,
    cycle_ms: int,
    blank_leds: int,
    saturation_percent: int,
    first_family: bool = True,
) -> list[str]:
    colors = [color for color in palette if color] or list(DEFAULT_FALLBACK_PALETTE)
    color = adjust_hex_saturation(colors[0], saturation_percent)
    visible_slots = led_count + 1
    total_slots = visible_slots + blank_leds
    blank_ms = max(20, round(cycle_ms * blank_leds / total_slots))
    leading_off_ms = 17 if first_family else 0
    sweep_ms = max(60, cycle_ms - blank_ms - leading_off_ms)
    if led_count == 2:
        pulse_ms = max(40, round(sweep_ms * 2 / 3))
        delay_ms = max(20, sweep_ms - pulse_ms)
        step_line = (
            f"0:{color} {_format_led_ms(pulse_ms)} pulse;"
            f"1:{color} {_format_led_ms(pulse_ms)} pulse {_format_led_ms(delay_ms)}"
        )
    else:
        pulse_ms = max(34, round(sweep_ms * 2 / (led_count + 1)))
        step_delay = max(17, (sweep_ms - pulse_ms) // (led_count - 1))
        step_line = ";".join(
            f"{idx}:{color} {_format_led_ms(pulse_ms)} pulse"
            if idx == 0
            else f"{idx}:{color} {_format_led_ms(pulse_ms)} pulse {_format_led_ms(idx * step_delay)}"
            for idx in range(led_count)
        )
        blank_ms = max(20, cycle_ms - leading_off_ms - pulse_ms - step_delay * (led_count - 1))
    lines = ["off"] if first_family else []
    lines.append(step_line)
    lines.append(f"off {_format_led_ms(blank_ms)}")
    return lines


def _render_family_gap_compact_pulse(
    palette: Sequence[str],
    *,
    led_count: int,
    cycle_ms: int,
    blank_leds: int,
    saturation_percent: int,
    first_family: bool = True,
) -> list[str]:
    band_size = 2 if led_count == 2 else 4
    band = [
        adjust_hex_saturation(color, saturation_percent)
        for color in _band_colors(palette, band_leds=band_size, max_leds=band_size)
    ]
    visible_slots = led_count + (1 if led_count == 2 else 4)
    total_slots = visible_slots + blank_leds
    blank_ms = max(20, round(cycle_ms * blank_leds / total_slots))
    leading_off_ms = 17 if first_family else 0
    sweep_ms = max(60, cycle_ms - blank_ms - leading_off_ms)
    pulse_ms = max(40, round(sweep_ms * 2 / 3))
    delay_ms = max(20, sweep_ms - pulse_ms)
    p_str = _format_led_ms(pulse_ms)
    d_str = _format_led_ms(delay_ms)
    lines = ["off"] if first_family else []
    if led_count == 2:
        lines.append(f"0:{band[0]} {p_str} pulse;1:{band[1]} {p_str} pulse {d_str}")
    else:
        b0, b1, b2, b3 = band
        lines.append(
            f"{b0} {b1} {b2} {b3} {p_str} pulse;"
            f"4:{b0} 5:{b1} 6:{b2} 7:{b3} {p_str} pulse {d_str}"
        )
    lines.append(f"off {_format_led_ms(blank_ms)}")
    return lines


def _gap_model_body(
    families: Sequence[ModelColorFamily],
    *,
    led_count: int,
    cycle_ms: int,
    band_leds: int,
    blank_leds: int,
    saturation_percent: int,
) -> str:
    """Build a non-wrapping sweep + blank-gap program within 512B/20L budget."""
    max_body_bytes = MAX_LED_BYTES - 16
    max_body_lines = MAX_LED_LINES - 1

    if len(families) == 1:
        band = _sweep_band_for_device(
            families[0].palette,
            band_leds=band_leds,
            led_count=led_count,
            saturation_percent=saturation_percent,
        )
        strides = [step for step in (1, 2, 3, 4) if step <= len(band)]
        for stride in strides:
            for pack in (False, True):
                lines = _render_family_gap_sweep(
                    band,
                    led_count=led_count,
                    cycle_ms=cycle_ms,
                    blank_leds=blank_leds,
                    stride=stride,
                    pack=pack,
                    first_family=True,
                )
                lines.append("repeat")
                candidate = "\n".join(lines)
                if (
                    len(candidate.encode("utf-8")) <= max_body_bytes
                    and len(lines) <= max_body_lines
                ):
                    return candidate
        return "\n".join(
            [
                *_render_family_gap_compact_pulse(
                    families[0].palette,
                    led_count=led_count,
                    cycle_ms=cycle_ms,
                    blank_leds=blank_leds,
                    saturation_percent=saturation_percent,
                    first_family=True,
                ),
                "repeat",
            ]
        )

    band_caps: list[int] = []
    for cap in (band_leds, 4, 2, 1):
        if cap <= band_leds and cap not in band_caps:
            band_caps.append(cap)

    for limit in range(len(families), 0, -1):
        subset = families[:limit]
        for cap in band_caps:
            bands = [
                _sweep_band_for_device(
                    family.palette,
                    band_leds=cap,
                    led_count=led_count,
                    saturation_percent=saturation_percent,
                )
                for family in subset
            ]
            min_len = min(len(band) for band in bands)
            strides = [step for step in (1, 2, 3, 4) if step <= min_len]
            for stride in strides:
                for pack in (False, True):
                    lines: list[str] = []
                    for idx, band in enumerate(bands):
                        lines.extend(
                            _render_family_gap_sweep(
                                band,
                                led_count=led_count,
                                cycle_ms=cycle_ms,
                                blank_leds=blank_leds,
                                stride=stride,
                                pack=pack,
                                first_family=(idx == 0),
                            )
                        )
                    lines.append("repeat")
                    candidate = "\n".join(lines)
                    if (
                        len(candidate.encode("utf-8")) <= max_body_bytes
                        and len(lines) <= max_body_lines
                    ):
                        return candidate

        if band_leds == 1:
            lines = []
            for idx, family in enumerate(subset):
                lines.extend(
                    _render_family_gap_staggered_single_pulse(
                        family.palette,
                        led_count=led_count,
                        cycle_ms=cycle_ms,
                        blank_leds=blank_leds,
                        saturation_percent=saturation_percent,
                        first_family=(idx == 0),
                    )
                )
            lines.append("repeat")
            candidate = "\n".join(lines)
            if (
                len(candidate.encode("utf-8")) <= max_body_bytes
                and len(lines) <= max_body_lines
            ):
                return candidate

        lines = []
        for idx, family in enumerate(subset):
            lines.extend(
                _render_family_gap_compact_pulse(
                    family.palette,
                    led_count=led_count,
                    cycle_ms=cycle_ms,
                    blank_leds=blank_leds,
                    saturation_percent=saturation_percent,
                    first_family=(idx == 0),
                )
            )
        lines.append("repeat")
        candidate = "\n".join(lines)
        if (
            len(candidate.encode("utf-8")) <= max_body_bytes
            and len(lines) <= max_body_lines
        ):
            return candidate

    return "\n".join(
        [
            *_render_family_gap_compact_pulse(
                families[0].palette,
                led_count=led_count,
                cycle_ms=cycle_ms,
                blank_leds=blank_leds,
                saturation_percent=saturation_percent,
                first_family=True,
            ),
            "repeat",
        ]
    )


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
