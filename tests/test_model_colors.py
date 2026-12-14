from __future__ import annotations

import hashlib
import io
import json
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sidepulse.antigravity_hook import normalize_payload as normalize_antigravity_payload
from sidepulse.battery import BatterySnapshot
from sidepulse.collector import AgentMonitor, SourceSpec
from sidepulse.device_writer import DeviceCandidate, MAX_LED_BYTES, MAX_LED_LINES, validate_led_text
from sidepulse.herdr import _agent_report as herdr_agent_report
from sidepulse.hook import hook_log_main
from sidepulse.led_status import (
    builtin_animation_program,
    program_for_agent_mode,
    program_for_agent_snapshot,
)
from sidepulse.model_colors import (
    DEFAULT_MODEL_BAND_LEDS,
    DEFAULT_MODEL_BLANK_LEDS,
    DEFAULT_MODEL_CYCLE_SECONDS,
    DEFAULT_MODEL_SATURATION_PERCENT,
    MAX_MODEL_BAND_LEDS,
    MAX_MODEL_BLANK_LEDS,
    MAX_MODEL_CYCLE_SECONDS,
    MAX_MODEL_SATURATION_PERCENT,
    MIN_MODEL_BAND_LEDS,
    MIN_MODEL_BLANK_LEDS,
    MIN_MODEL_CYCLE_SECONDS,
    MIN_MODEL_SATURATION_PERCENT,
    ModelColorFamily,
    ModelColorSettings,
    adjust_hex_saturation,
    default_model_color_families,
    extract_model_from_payload,
    model_from_antigravity_transcript,
    model_from_transcript_file,
    normalize_model_band_leds,
    normalize_model_blank_leds,
    normalize_model_cycle_seconds,
    normalize_model_saturation_percent,
    parse_model_colors_editor_input,
    working_model_program,
)
from sidepulse.models import AgentMode, AgentStatus
from sidepulse.program_adapter import hook_report
from sidepulse.program_presentation import DaemonMonitor, ProgramMonitor
from sidepulse.program_status import ProgramState, StatusError, phone_update
from sidepulse.program_transport import ProgramServer, daemon_command
from sidepulse.service import SidePulseService
from sidepulse.settings import (
    AGENT_ANIMATION_PROFILE_CYAN,
    AGENT_ANIMATION_PROFILE_EMBER,
    AGENT_ANIMATION_PROFILE_NEON,
    AGENT_ANIMATION_PROFILE_PURPLE,
    AgentMonitorSettings,
    DarkHours,
    ExternalHoldSettings,
    FileHoldSource,
    LED_DISPLAY_AGENT,
    LED_DISPLAY_BATTERY,
    LED_DISPLAY_CUSTOM,
    LID_ANIMATION_CLOSED,
    ProcessHoldSource,
    SLEEP_PREVENTION_ALWAYS,
    load_settings,
    save_settings,
)
from sidepulse.t3code import T3CodeSource
from tests.test_opencode_provider import node_with_type_stripping, run_plugin


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    cleaned = hex_color.lstrip("#")
    return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))


def _dominant_color_name(
    rgb: tuple[int, int, int],
    palette_rgbs: dict[str, tuple[int, int, int]],
) -> str | None:
    if max(rgb) <= 8:
        return None
    norm = (rgb[0] ** 2 + rgb[1] ** 2 + rgb[2] ** 2) ** 0.5
    if norm <= 0:
        return None
    unit = tuple(channel / norm for channel in rgb)
    best_name: str | None = None
    best_dist = float("inf")
    for name, target in palette_rgbs.items():
        target_norm = (target[0] ** 2 + target[1] ** 2 + target[2] ** 2) ** 0.5
        target_unit = tuple(channel / target_norm for channel in target)
        dist = sum((a - b) ** 2 for a, b in zip(unit, target_unit))
        if dist < best_dist:
            best_dist = dist
            best_name = name
    # Reject linear roll transitions halfway between two palette stops (e.g., Gemini red+blue blend).
    return best_name if best_dist <= 0.01 else None


def _wasm_controller(led_count: int):
    try:
        from sidepulse.led_wasm import LedWasmUnavailableError, SdLedWasmController
    except ImportError as exc:  # pragma: no cover - non-macOS
        pytest.skip(str(exc))
    try:
        return SdLedWasmController(led_count=led_count)
    except LedWasmUnavailableError as exc:  # pragma: no cover - no JavaScriptCore
        pytest.skip(str(exc))


def _optional_wasm_controller(led_count: int):
    try:
        from sidepulse.led_wasm import LedWasmUnavailableError, SdLedWasmController
        return SdLedWasmController(led_count=led_count)
    except (ImportError, LedWasmUnavailableError):  # pragma: no cover - non-macOS
        return None


def _notch_helpers():
    try:
        from sidepulse.virtual_device import LED_CORE_BOOST, blended_led_color_at_x, tone_mapped_led_color
    except Exception as exc:  # pragma: no cover - non-macOS
        pytest.skip(str(exc))
    return LED_CORE_BOOST, blended_led_color_at_x, tone_mapped_led_color


def _status(
    *,
    provider: str = "antigravity",
    agent_id: str = "agent-1",
    mode: AgentMode = AgentMode.WORKING,
    model: str | None = None,
    stale: bool = False,
    updated_at: datetime | None = None,
) -> AgentStatus:
    return AgentStatus(
        provider=provider,
        agent_id=agent_id,
        display_name=f"session-{agent_id}",
        mode=mode,
        updated_at=updated_at or datetime.now(timezone.utc),
        event_name="UserPromptSubmit",
        session_id=f"sess-{agent_id}",
        model=model,
        stale=stale,
    )


@pytest.mark.parametrize(
    ("model", "expected_id", "expected_palette"),
    [
        ("grok", "grok", ("#FFFFFF", "#C8C8C8")),
        ("grok-4.6", "grok", ("#FFFFFF", "#C8C8C8")),
        ("xai/grok-code-fast", "grok", ("#FFFFFF", "#C8C8C8")),
        ("xai", "grok", ("#FFFFFF", "#C8C8C8")),
        ("claude", "claude", ("#D97757", "#FAF9F5")),
        ("claude-opus-4-6", "claude", ("#D97757", "#FAF9F5")),
        ("anthropic/claude-sonnet-4", "claude", ("#D97757", "#FAF9F5")),
        ("sonnet", "claude", ("#D97757", "#FAF9F5")),
        ("opus", "claude", ("#D97757", "#FAF9F5")),
        ("haiku", "claude", ("#D97757", "#FAF9F5")),
        ("gemini", "gemini", ("#3186FF", "#FC413D", "#FBBC04", "#00B95C")),
        ("gemini-2.5-pro", "gemini", ("#3186FF", "#FC413D", "#FBBC04", "#00B95C")),
        ("gemini-pro-orchestrator-neon", "gemini", ("#3186FF", "#FC413D", "#FBBC04", "#00B95C")),
        ("gpt", "openai", ("#FFFFFF", "#D0D0D0")),
        ("gpt-5.4", "openai", ("#FFFFFF", "#D0D0D0")),
        ("o1", "openai", ("#FFFFFF", "#D0D0D0")),
        ("o3-mini", "openai", ("#FFFFFF", "#D0D0D0")),
        ("o4-mini", "openai", ("#FFFFFF", "#D0D0D0")),
        ("chatgpt", "openai", ("#FFFFFF", "#D0D0D0")),
        ("openai/gpt-5", "openai", ("#FFFFFF", "#D0D0D0")),
        ("codex", "openai", ("#FFFFFF", "#D0D0D0")),
        (None, "fallback", ("#00E5FF",)),
        ("", "fallback", ("#00E5FF",)),
        ("antigravity", "fallback", ("#00E5FF",)),
        ("t3code", "fallback", ("#00E5FF",)),
        ("cursor", "fallback", ("#00E5FF",)),
        ("hero3", "fallback", ("#00E5FF",)),
        ("demo4", "fallback", ("#00E5FF",)),
        ("v1o1", "fallback", ("#00E5FF",)),
        ("unknown-model", "fallback", ("#00E5FF",)),
    ],
)
def test_builtin_model_family_resolution_and_defaults(model, expected_id, expected_palette):
    settings = ModelColorSettings()
    assert settings.cycle_seconds == DEFAULT_MODEL_CYCLE_SECONDS
    assert settings.band_leds == DEFAULT_MODEL_BAND_LEDS == 4
    family = settings.resolve_family(model)
    assert family.family_id == expected_id
    assert family.palette == expected_palette


def test_model_colors_settings_round_trip_clamping_backward_compat_and_validation(tmp_path):
    path = tmp_path / "settings.json"
    custom = ModelColorSettings(
        enabled=True,
        cycle_seconds=3.5,
        band_leds=6,
        fallback=("#112233",),
        families=(
            ModelColorFamily("custom-ai", "Custom AI", ("custom-*",), ("#AA00FF", "#00FFAA")),
            *default_model_color_families(),
        ),
    )
    save_settings(AgentMonitorSettings(model_colors=custom), path)
    loaded = load_settings(path)
    assert loaded.model_colors == custom
    assert loaded.model_colors.band_leds == 6
    assert loaded.model_colors.resolve_family("custom-v1").family_id == "custom-ai"

    # Backward compatibility: Stage 3/4 settings.json without band_leds defaults to 4.
    path.write_text(
        json.dumps(
            {
                "model_colors": {
                    "enabled": True,
                    "cycle_seconds": 3.0,
                    "fallback": ["#00E5FF"],
                }
            }
        )
    )
    legacy_loaded = load_settings(path).model_colors
    assert legacy_loaded.band_leds == 4
    assert legacy_loaded.cycle_seconds == 3.0
    assert legacy_loaded.families == default_model_color_families()

    # Clamping and malformed band_leds recovery.
    assert normalize_model_band_leds(0) == MIN_MODEL_BAND_LEDS
    assert normalize_model_band_leds(-5) == MIN_MODEL_BAND_LEDS
    assert normalize_model_band_leds(9) == MAX_MODEL_BAND_LEDS
    assert normalize_model_band_leds(99) == MAX_MODEL_BAND_LEDS
    assert normalize_model_band_leds(4, max_leds=2) == 2
    assert normalize_model_band_leds(0, max_leds=2) == 1
    assert normalize_model_band_leds(float("nan")) == 4
    assert normalize_model_band_leds(float("inf")) == 4
    assert normalize_model_band_leds(True) == 4
    assert normalize_model_band_leds("6") == 4

    path.write_text(
        json.dumps(
            {
                "model_colors": {
                    "enabled": "nope",
                    "cycle_seconds": -5,
                    "band_leds": 99,
                    "fallback": ["bad"],
                }
            }
        )
    )
    recovered = load_settings(path).model_colors
    assert recovered.enabled is True
    assert recovered.cycle_seconds == 0.5
    assert recovered.band_leds == 8
    assert recovered.fallback == ("#00E5FF",)
    assert recovered.families == default_model_color_families()

    path.write_text(json.dumps({"model_colors": {"band_leds": 0}}))
    assert load_settings(path).model_colors.band_leds == 1
    path.write_text(json.dumps({"model_colors": {"band_leds": "invalid"}}))
    assert load_settings(path).model_colors.band_leds == 4

    # with_model_color_band_leds clamps and updates cleanly.
    assert AgentMonitorSettings().with_model_color_band_leds(0).model_colors.band_leds == 1
    assert AgentMonitorSettings().with_model_color_band_leds(15).model_colors.band_leds == 8

    # Dict-form families in settings.json are supported too.
    path.write_text(
        json.dumps(
            {
                "model_colors": {
                    "families": {
                        "local-llm": {"name": "Local", "matches": ["llama*"], "palette": ["#FF8800"]},
                    }
                }
            }
        )
    )
    dict_loaded = load_settings(path).model_colors
    assert dict_loaded.band_leds == 4
    assert dict_loaded.resolve_family("llama-3.3").palette == ("#FF8800",)

    # Strict editor validation clamps whole numbers and rejects non-whole inputs.
    valid_json = json.dumps([f.to_dict() for f in default_model_color_families()])
    parsed = parse_model_colors_editor_input(
        enabled=False,
        cycle_text="1.5",
        band_leds_text="12",
        fallback_text="#00e5ff",
        families_json=valid_json,
    )
    assert parsed.enabled is False
    assert parsed.cycle_seconds == 1.5
    assert parsed.band_leds == 8
    assert parsed.fallback == ("#00E5FF",)

    parsed_min = parse_model_colors_editor_input(
        enabled=True,
        cycle_text="2",
        band_leds_text="0",
        fallback_text="#00E5FF",
        families_json=valid_json,
    )
    assert parsed_min.band_leds == 1

    with pytest.raises(ValueError):
        parse_model_colors_editor_input(
            enabled=True, cycle_text="2", band_leds_text="2.5", fallback_text="#00E5FF", families_json=valid_json
        )
    with pytest.raises(ValueError):
        parse_model_colors_editor_input(
            enabled=True, cycle_text="2", band_leds_text="abc", fallback_text="#00E5FF", families_json=valid_json
        )
    with pytest.raises(ValueError):
        parse_model_colors_editor_input(enabled=True, cycle_text="abc", fallback_text="#00E5FF", families_json=valid_json)
    with pytest.raises(ValueError):
        parse_model_colors_editor_input(enabled=True, cycle_text="0.1", fallback_text="#00E5FF", families_json=valid_json)
    with pytest.raises(ValueError):
        parse_model_colors_editor_input(enabled=True, cycle_text="2", fallback_text="cyan", families_json=valid_json)
    with pytest.raises(ValueError):
        parse_model_colors_editor_input(enabled=True, cycle_text="2", fallback_text="#00E5FF", families_json="{bad")
    with pytest.raises(ValueError):
        parse_model_colors_editor_input(
            enabled=True,
            cycle_text="2",
            fallback_text="#00E5FF",
            families_json=json.dumps([{"id": "fallback", "matches": ["x"], "palette": ["#FFFFFF"]}]),
        )


def _rgb_l1(a: tuple[int, int, int], b: tuple[int, int, int]) -> int:
    return sum(abs(ca - cb) for ca, cb in zip(a, b))


@pytest.mark.parametrize("led_count", [8, 2])
@pytest.mark.parametrize(
    ("model", "expected_palette"),
    [
        ("grok-4.6", ("#FFFFFF", "#C8C8C8")),
        ("claude-opus-4-6", ("#D97757", "#FAF9F5")),
        ("gemini-2.5-pro", ("#3186FF", "#FC413D", "#FBBC04", "#00B95C")),
        ("gpt-5.4", ("#FFFFFF", "#D0D0D0")),
        (None, ("#00E5FF",)),
        ("unknown-model", ("#00E5FF",)),
    ],
)
def test_single_working_model_generates_valid_leds_for_pro_dot_and_wasm(led_count, model, expected_palette):
    settings = AgentMonitorSettings()
    statuses = (_status(mode=AgentMode.TOOL_RUNNING, model=model),)
    program = program_for_agent_snapshot(
        AgentMode.TOOL_RUNNING,
        statuses,
        settings=settings,
        led_count=led_count,
    )
    assert len(program.encode("utf-8")) <= MAX_LED_BYTES
    assert len(program.splitlines()) <= MAX_LED_LINES
    validate_led_text(program)
    assert "roll " in program
    assert "pulse" not in program
    assert program.splitlines()[-1].strip() == "repeat"

    scaled = program_for_agent_snapshot(
        AgentMode.TOOL_RUNNING,
        statuses,
        settings=settings,
        led_count=led_count,
        brightness=128,
    )
    assert len(scaled.encode("utf-8")) <= MAX_LED_BYTES
    assert len(scaled.splitlines()) <= MAX_LED_LINES
    validate_led_text(scaled)
    assert scaled.startswith("brightness 128\n")
    assert "roll " in scaled
    assert "pulse" not in scaled

    for color in expected_palette:
        assert color in program

    controller = _wasm_controller(led_count)
    parsed = controller.parse(program, 0)
    assert parsed.ok, parsed
    sampled = {ms: controller.step(ms) for ms in range(0, 2101, 10)}
    frames = list(sampled.values())
    non_black = [rgb for frame in frames for rgb in frame if max(rgb) > 0]
    assert non_black

    # Verify every expected palette color lights up cleanly and travels across LED positions.
    for hex_color in expected_palette:
        target = _hex_to_rgb(hex_color)
        for led_idx in range(led_count):
            assert any(
                _rgb_l1(frame[led_idx], target) <= 12 for frame in frames
            ), f"{hex_color} did not travel across LED {led_idx} ({led_count}-LED) for {model}"

    if led_count == 8:
        painted_tokens = program.splitlines()[0].split()
        assert len(painted_tokens) == 4
        assert "#000000" not in painted_tokens
        assert set(painted_tokens) <= set(expected_palette)
        # Default 4-LED traveling band leaves the other 4 LEDs off at any moment and turns every LED off part of the lap.
        assert [rgb != (0, 0, 0) for rgb in sampled[0]] == [True, True, True, True, False, False, False, False]
        for ms, frame in sampled.items():
            assert any(rgb == (0, 0, 0) for rgb in frame), f"Expected off LEDs at {ms}ms, got {frame}"
            assert any(max(rgb) > 0 for rgb in frame), f"Expected lit band at {ms}ms, got {frame}"
        for led_idx in range(8):
            assert any(frame[led_idx] == (0, 0, 0) for frame in frames)

    if len(expected_palette) == 1:
        cyan = _hex_to_rgb(expected_palette[0])
        if led_count == 2:
            assert "#00E5FF #000000" in program
            assert _rgb_l1(sampled[0][0], cyan) <= 12
            assert _rgb_l1(sampled[0][1], (0, 0, 0)) <= 12
            assert any(
                _rgb_l1(sampled[ms][0], (0, 0, 0)) <= 12 and _rgb_l1(sampled[ms][1], cyan) <= 12
                for ms in range(980, 1061, 10)
            )
    elif led_count == 2 and len(expected_palette) == 2:
        c0, c1 = (_hex_to_rgb(expected_palette[0]), _hex_to_rgb(expected_palette[1]))
        assert _rgb_l1(sampled[0][0], c0) <= 12
        assert _rgb_l1(sampled[0][1], c1) <= 12
        assert any(
            _rgb_l1(sampled[ms][0], c1) <= 12 and _rgb_l1(sampled[ms][1], c0) <= 12
            for ms in range(980, 1061, 10)
        )


def test_default_four_led_traveling_band_for_builtin_families_and_fallback():
    cases = [
        (
            ModelColorSettings().resolve_family("claude-opus-4-6"),
            "#D97757 #D97757 #FAF9F5 #FAF9F5",
        ),
        (
            ModelColorSettings().resolve_family("grok-4.6"),
            "#FFFFFF #FFFFFF #C8C8C8 #C8C8C8",
        ),
        (
            ModelColorSettings().resolve_family("gpt-5.4"),
            "#FFFFFF #FFFFFF #D0D0D0 #D0D0D0",
        ),
        (
            ModelColorSettings().resolve_family("gemini-2.5-pro"),
            "#3186FF #FC413D #FBBC04 #00B95C",
        ),
        (
            ModelColorSettings().fallback_family(),
            "#00E5FF #00E5FF #00E5FF #00E5FF",
        ),
    ]

    for family, expected_paint_line in cases:
        ctrl8 = _wasm_controller(8)
        program = working_model_program((family,), led_count=8, cycle_seconds=2.0)
        assert program.splitlines() == [expected_paint_line, "roll 2000ms linear", "repeat"]
        validate_led_text(program)
        assert ctrl8.parse(program, 0).ok

        start_frame = ctrl8.step(0)
        for idx, hex_color in enumerate(expected_paint_line.split()):
            assert _rgb_l1(start_frame[idx], _hex_to_rgb(hex_color)) <= 8
        for idx in range(4, 8):
            assert start_frame[idx] == (0, 0, 0)

        half_lap_frames = [ctrl8.step(ms) for ms in range(1010, 1022)]
        assert any(
            all(frame[idx] == (0, 0, 0) for idx in range(0, 4))
            and all(
                _rgb_l1(frame[idx], _hex_to_rgb(hex_color)) <= 8
                for idx, hex_color in enumerate(expected_paint_line.split(), start=4)
            )
            for frame in half_lap_frames
        )


@pytest.mark.parametrize("band_leds", list(range(1, 9)))
def test_band_length_rules_for_shorter_equal_longer_palettes_and_dot(band_leds):
    claude = ModelColorSettings().resolve_family("claude-opus-4-6")
    gemini = ModelColorSettings().resolve_family("gemini-2.5-pro")
    fallback = ModelColorSettings().fallback_family()
    three_color = ModelColorFamily(
        "three", "Three", ("three",), ("#FF0000", "#00FF00", "#0000FF")
    )

    expected_lines = {
        "claude": {
            1: "#D97757 #000000",
            2: "#D97757 #FAF9F5",
            3: "#D97757 #D97757 #FAF9F5",
            4: "#D97757 #D97757 #FAF9F5 #FAF9F5",
            5: "#D97757 #D97757 #D97757 #FAF9F5 #FAF9F5",
            6: "#D97757 #D97757 #D97757 #FAF9F5 #FAF9F5 #FAF9F5",
            7: "#D97757 #D97757 #D97757 #D97757 #FAF9F5 #FAF9F5 #FAF9F5",
            8: "#D97757 #D97757 #D97757 #D97757 #FAF9F5 #FAF9F5 #FAF9F5 #FAF9F5",
        },
        "gemini": {
            1: "#3186FF #000000",
            2: "#3186FF #FC413D",
            3: "#3186FF #FC413D #FBBC04",
            4: "#3186FF #FC413D #FBBC04 #00B95C",
            5: "#3186FF #3186FF #FC413D #FBBC04 #00B95C",
            6: "#3186FF #3186FF #FC413D #FBBC04 #FBBC04 #00B95C",
            7: "#3186FF #3186FF #FC413D #FC413D #FBBC04 #FBBC04 #00B95C",
            8: "#3186FF #3186FF #FC413D #FC413D #FBBC04 #FBBC04 #00B95C #00B95C",
        },
        "three": {
            1: "#FF0000 #000000",
            2: "#FF0000 #00FF00",
            3: "#FF0000 #00FF00 #0000FF",
            4: "#FF0000 #FF0000 #00FF00 #0000FF",
            5: "#FF0000 #FF0000 #00FF00 #00FF00 #0000FF",
            6: "#FF0000 #FF0000 #00FF00 #00FF00 #0000FF #0000FF",
            7: "#FF0000 #FF0000 #FF0000 #00FF00 #00FF00 #0000FF #0000FF",
            8: "#FF0000 #FF0000 #FF0000 #00FF00 #00FF00 #00FF00 #0000FF #0000FF",
        },
        "fallback": {
            1: "#00E5FF #000000",
            2: "#00E5FF #00E5FF",
            3: "#00E5FF #00E5FF #00E5FF",
            4: "#00E5FF #00E5FF #00E5FF #00E5FF",
            5: "#00E5FF #00E5FF #00E5FF #00E5FF #00E5FF",
            6: "#00E5FF #00E5FF #00E5FF #00E5FF #00E5FF #00E5FF",
            7: "#00E5FF #00E5FF #00E5FF #00E5FF #00E5FF #00E5FF #00E5FF",
            8: "#00E5FF #00E5FF #00E5FF #00E5FF #00E5FF #00E5FF #00E5FF #00E5FF",
        },
    }

    ctrl8 = _wasm_controller(8)
    for key, family in (("claude", claude), ("gemini", gemini), ("three", three_color), ("fallback", fallback)):
        prog8 = working_model_program((family,), led_count=8, band_leds=band_leds)
        validate_led_text(prog8)
        assert prog8.splitlines()[0] == expected_lines[key][band_leds]
        assert ctrl8.parse(prog8, 0).ok
        frame0 = ctrl8.step(0)
        assert sum(1 for rgb in frame0 if max(rgb) > 0) == band_leds
        assert sum(1 for rgb in frame0 if rgb == (0, 0, 0)) == 8 - band_leds

    # Dot (2 LEDs): N=1 lights 1 LED traveling between positions; N>=2 preserves 2-color behavior.
    ctrl2 = _wasm_controller(2)
    claude_dot = working_model_program((claude,), led_count=2, band_leds=band_leds)
    gemini_dot = working_model_program((gemini,), led_count=2, band_leds=band_leds)
    fallback_dot = working_model_program((fallback,), led_count=2, band_leds=band_leds)
    for prog2 in (claude_dot, gemini_dot, fallback_dot):
        validate_led_text(prog2)
        assert ctrl2.parse(prog2, 0).ok

    if band_leds == 1:
        assert claude_dot.splitlines()[0] == "#D97757 #000000"
        assert gemini_dot.splitlines()[0] == "#3186FF #000000"
        assert fallback_dot.splitlines()[0] == "#00E5FF #000000"
        assert ctrl2.parse(claude_dot, 0).ok
        dot_t0 = ctrl2.step(0)
        dot_half = [ctrl2.step(ms) for ms in range(1010, 1022)]
        assert _rgb_l1(dot_t0[0], _hex_to_rgb("#D97757")) <= 8
        assert dot_t0[1] == (0, 0, 0)
        assert any(
            frame[0] == (0, 0, 0) and _rgb_l1(frame[1], _hex_to_rgb("#D97757")) <= 8
            for frame in dot_half
        )
    else:
        assert claude_dot.splitlines()[0] == "#D97757 #FAF9F5"
        assert "#3186FF #FC413D" in gemini_dot
        assert "#FBBC04 #00B95C" in gemini_dot
        assert fallback_dot.splitlines()[0] == "#00E5FF #000000"


def test_notch_renderer_shows_visible_motion_for_all_builtin_families_and_fallback():
    LED_CORE_BOOST, blended_led_color_at_x, tone_mapped_led_color = _notch_helpers()

    controller = _wasm_controller(8)
    settings = AgentMonitorSettings()
    for model in ("grok-4.6", "claude-opus-4-6", "gemini-2.5-pro", "gpt-5.4", None):
        program = program_for_agent_snapshot(
            AgentMode.WORKING,
            (_status(mode=AgentMode.WORKING, model=model),),
            settings=settings,
            led_count=8,
        )
        parsed = controller.parse(program, 0)
        assert parsed.ok, (model, parsed)

        def render_notch(ms: int) -> tuple[list[tuple[int, int, int]], list[tuple[float, float, float, float]]]:
            pixels = controller.step(ms)
            rgba = [
                (r / 255.0, g / 255.0, b / 255.0, max(r, g, b) / 255.0)
                for r, g, b in pixels[:8]
            ]
            out = []
            for idx in range(8):
                blended = blended_led_color_at_x(rgba, (idx + 0.5) * 10.0, 10.0)
                out.append(tone_mapped_led_color(*blended, boost=LED_CORE_BOOST, alpha_scale=0.92))
            return pixels[:8], out

        early_raw, early_notch = render_notch(20)
        quarter_raw, quarter_notch = render_notch(520)
        assert len(early_notch) == 8 and len(quarter_notch) == 8

        # Raw 8-LED hardware output has lit band + dark LEDs and moves between t=20ms and quarter-lap t=520ms.
        for raw_sample in (early_raw, quarter_raw):
            assert any(rgb == (0, 0, 0) for rgb in raw_sample), f"Expected off LEDs for {model}: {raw_sample}"
            assert any(max(rgb) > 0 for rgb in raw_sample), f"Expected lit LEDs for {model}: {raw_sample}"
            raw_spread = max(
                max(led[ch] for led in raw_sample) - min(led[ch] for led in raw_sample)
                for ch in range(3)
            )
            assert raw_spread >= 40, f"Raw 8-LED output rendered flat for {model}: {raw_sample}"
        raw_motion = max(
            abs(a[ch] - b[ch])
            for a, b in zip(early_raw, quarter_raw)
            for ch in range(3)
        )
        assert raw_motion >= 40, f"Raw 8-LED output showed insufficient motion for {model}: {early_raw} vs {quarter_raw}"

        # Every family and fallback shows clear spatial contrast and motion in Notch tone-mapping.
        for notch_sample in (early_notch, quarter_notch):
            channel_spread = max(
                max(led[ch] for led in notch_sample) - min(led[ch] for led in notch_sample)
                for ch in range(4)
            )
            assert channel_spread > 0.15, f"Notch rendered flat for {model}: {notch_sample}"
        motion_delta = max(
            abs(a[ch] - b[ch])
            for a, b in zip(early_notch, quarter_notch)
            for ch in range(4)
        )
        assert motion_delta > 0.25, f"Notch showed insufficient motion for {model}: {early_notch} vs {quarter_notch}"


@pytest.mark.parametrize("led_count", [8, 2])
def test_multiple_working_models_play_sequential_passes_and_repeat_without_mixing(led_count):
    settings = AgentMonitorSettings(
        model_colors=ModelColorSettings(cycle_seconds=2.0),
    )
    statuses = (
        _status(agent_id="g1", mode=AgentMode.WORKING, model="gemini-2.5-pro"),
        _status(agent_id="c1", mode=AgentMode.LONG_TASK_PROGRESS, model="claude-sonnet-4"),
    )
    program = program_for_agent_snapshot(
        AgentMode.LONG_TASK_PROGRESS,
        statuses,
        settings=settings,
        led_count=led_count,
    )
    assert len(program.encode("utf-8")) <= MAX_LED_BYTES
    assert len(program.splitlines()) <= MAX_LED_LINES
    validate_led_text(program)
    assert "roll " in program
    assert "pulse" not in program

    controller = _wasm_controller(led_count)
    parsed = controller.parse(program, 0)
    assert parsed.ok, parsed

    # Config order puts Claude (#D97757, #FAF9F5) before Gemini (#3186FF, #FC413D, #FBBC04, #00B95C).
    claude_refs = {"claude": _hex_to_rgb("#D97757"), "claude_hi": _hex_to_rgb("#FAF9F5")}
    gemini_refs = {
        "g_blue": _hex_to_rgb("#3186FF"),
        "g_red": _hex_to_rgb("#FC413D"),
        "g_yellow": _hex_to_rgb("#FBBC04"),
        "g_green": _hex_to_rgb("#00B95C"),
    }
    all_refs = {**claude_refs, **gemini_refs}

    # Step monotonically so SdLedWasmController's clock never moves backwards.
    frames = {ms: controller.step(ms) for ms in range(0, 6001, 20)}
    for boundary in (2160, 4160):
        assert all(max(rgb) == 0 for rgb in frames[boundary])

    # Every individual frame must belong to a single model palette (no color mixing).
    for ms, frame in frames.items():
        frame_colors = {
            name
            for rgb in frame
            if (name := _dominant_color_name(rgb, all_refs)) is not None
        }
        assert not (frame_colors & set(claude_refs) and frame_colors & set(gemini_refs)), (
            f"Mixed Claude and Gemini at {ms}ms ({led_count} LEDs): {frame_colors}"
        )

    def seen_in_window(start_ms: int, end_ms: int) -> set[str]:
        return {
            name
            for ms in range(start_ms, end_ms, 20)
            for rgb in frames[ms]
            if (name := _dominant_color_name(rgb, all_refs)) is not None
        }

    # On both 8 and 2 LEDs, off 160ms cosine closes pass 1 cleanly at t=2160 before pass 2 opens; same at t=4160.
    pass1 = seen_in_window(160, 2000)
    pass2 = seen_in_window(2160, 4000)
    pass3 = seen_in_window(4160, 6000)

    assert pass1 and pass1 <= set(claude_refs), f"Expected only Claude in pass 1, got {pass1}"
    assert set(claude_refs) <= pass1
    assert pass2 and pass2 <= set(gemini_refs), f"Expected only Gemini in pass 2, got {pass2}"
    assert set(gemini_refs) <= pass2, f"Expected all 4 Gemini colors on {led_count} LEDs, got {pass2}"
    assert pass3 and pass3 <= set(claude_refs), f"Expected repeat back to Claude in pass 3, got {pass3}"

    # Verify each turn actually scrolls colors across LEDs (not fixed-position color brightness pulses).
    check_leds = (0, 4) if led_count == 8 else (0, 1)
    for led_idx in check_leds:
        for cname, crgb in claude_refs.items():
            assert any(
                _rgb_l1(frames[ms][led_idx], crgb) <= 15 for ms in range(320, 2001, 20)
            ), f"{cname} did not travel across LED {led_idx} during Pass 1 ({led_count} LEDs)"
        for gname, grgb in gemini_refs.items():
            assert any(
                _rgb_l1(frames[ms][led_idx], grgb) <= 15 for ms in range(2320, 4001, 20)
            ), f"{gname} did not travel across LED {led_idx} during Pass 2 ({led_count} LEDs)"
    if led_count == 8:
        assert any(rgb == (0, 0, 0) for rgb in frames[1000])
        assert any(rgb == (0, 0, 0) for rgb in frames[3000])


def test_configurable_cycle_length_scales_pass_duration():
    families = (
        ModelColorSettings().resolve_family("claude-opus-4-6"),
        ModelColorSettings().resolve_family("gemini-2.5-pro"),
    )
    fast = working_model_program(families, led_count=8, cycle_seconds=1.0)
    slow = working_model_program(families, led_count=8, cycle_seconds=3.5)
    assert fast != slow
    validate_led_text(fast)
    validate_led_text(slow)

    controller = _wasm_controller(8)
    assert controller.parse(fast, 0).ok
    fast_frames = {ms: controller.step(ms) for ms in range(0, 2001, 20)}
    # At 1.0s/model, Claude runs 0..1000ms and Gemini fades in at 1080..1160ms and rolls through 2000ms.
    gemini_blue = _hex_to_rgb("#3186FF")
    claude_spark = _hex_to_rgb("#D97757")
    assert any(
        sum(abs(a - b) for a, b in zip(rgb, claude_spark)) <= 12
        for ms in range(160, 1001, 20)
        for rgb in fast_frames[ms]
    )
    assert any(
        sum(abs(a - b) for a, b in zip(rgb, gemini_blue)) <= 12
        for ms in range(1140, 2001, 20)
        for rgb in fast_frames[ms]
    )

    assert controller.parse(slow, 0).ok
    slow_frames = {ms: controller.step(ms) for ms in range(0, 7001, 40)}
    # At 3.5s/model, t=1160..2000ms is still purely inside Claude's pass, and Gemini rolls after 3500ms.
    assert any(
        sum(abs(a - b) for a, b in zip(rgb, claude_spark)) <= 12
        for ms in range(1160, 2001, 40)
        for rgb in slow_frames[ms]
    )
    assert not any(
        sum(abs(a - b) for a, b in zip(rgb, gemini_blue)) <= 12
        for ms in range(1160, 3501, 40)
        for rgb in slow_frames[ms]
    )
    assert any(
        sum(abs(a - b) for a, b in zip(rgb, gemini_blue)) <= 12
        for ms in range(3800, 7001, 40)
        for rgb in slow_frames[ms]
    )


@pytest.mark.parametrize("led_count", [8, 2])
@pytest.mark.parametrize("band_leds", [1, 2, 4, 6, 8])
@pytest.mark.parametrize("family_count", [1, 2, 4, 5, 6, 10])
@pytest.mark.parametrize("cycle_seconds", [0.5, 2.0, 30.0])
@pytest.mark.parametrize("brightness", [255, 128])
def test_many_working_families_stay_within_hardware_limits(led_count, band_leds, family_count, cycle_seconds, brightness):
    many = tuple(
        ModelColorFamily(
            family_id=f"model-{idx}",
            name=f"Model {idx}",
            matches=(f"model-{idx}",),
            palette=(f"#{(idx * 29) % 256:02X}80FF", "#FFFFFF"),
        )
        for idx in range(family_count)
    )
    program = working_model_program(
        many,
        led_count=led_count,
        cycle_seconds=cycle_seconds,
        band_leds=band_leds,
        brightness=brightness,
    )
    assert len(program.encode("utf-8")) <= MAX_LED_BYTES
    assert len(program.splitlines()) <= MAX_LED_LINES
    assert "roll " in program
    assert "pulse" not in program
    validate_led_text(program)
    controller = _wasm_controller(led_count)
    assert controller.parse(program, 0).ok


@pytest.mark.parametrize("led_count", [8, 2])
def test_all_builtin_families_plus_fallback_fit_with_brightness(led_count):
    all_five = (*default_model_color_families(), ModelColorSettings().fallback_family())
    program = working_model_program(all_five, led_count=led_count, cycle_seconds=2.0, brightness=128)
    assert len(program.encode("utf-8")) <= MAX_LED_BYTES
    assert len(program.splitlines()) <= MAX_LED_LINES
    validate_led_text(program)
    assert "roll " in program
    assert "pulse" not in program
    for family in all_five:
        assert family.palette[0] in program
    controller = _wasm_controller(led_count)
    assert controller.parse(program, 0).ok


def test_all_band_lengths_and_one_to_ten_families_respect_hardware_limits():
    controllers = {8: _wasm_controller(8), 2: _wasm_controller(2)}
    ten_families = tuple(
        ModelColorFamily(
            family_id=f"model-{idx}",
            name=f"Model {idx}",
            matches=(f"model-{idx}",),
            palette=(f"#{(idx * 29) % 256:02X}80FF", "#FFFFFF"),
        )
        for idx in range(10)
    )
    for led_count in (8, 2):
        controller = controllers[led_count]
        for band_leds in range(1, 9):
            for family_count in range(1, 11):
                for brightness in (255, 128):
                    program = working_model_program(
                        ten_families[:family_count],
                        led_count=led_count,
                        cycle_seconds=2.0,
                        band_leds=band_leds,
                        brightness=brightness,
                    )
                    assert len(program.encode("utf-8")) <= MAX_LED_BYTES
                    assert len(program.splitlines()) <= MAX_LED_LINES
                    validate_led_text(program)
                    assert "roll " in program
                    assert "pulse" not in program
                    assert controller.parse(program, 0).ok
                    # When hardware limits force truncation, earlier families stay in config order.
                    assert ten_families[0].palette[0] in program
                    seen_positions = [
                        program.find(family.palette[0])
                        for family in ten_families[:family_count]
                        if family.palette[0] in program
                    ]
                    assert seen_positions == sorted(seen_positions)
                    # Contiguous prefix only: no skipped middle family before a kept later family.
                    included_count = len(seen_positions)
                    for idx in range(included_count):
                        assert ten_families[idx].palette[0] in program


@pytest.mark.parametrize("led_count", [8, 2])
def test_builtin_profile_working_animations_and_custom_working_unchanged(led_count):
    for anim_id in ("cyan-roll", "neon-roll", "ember-tide", "purple-tide"):
        raw = builtin_animation_program(anim_id, led_count)
        assert "pulse" in raw
        assert "roll " not in raw
        mode_prog = program_for_agent_mode(
            AgentMode.WORKING,
            led_count=led_count,
            animation_style=anim_id,
        )
        assert mode_prog == raw

    claude = _status(agent_id="c", mode=AgentMode.WORKING, model="claude-opus-4-6")
    unknown = _status(agent_id="u", mode=AgentMode.WORKING, model=None)
    for profile_id, expected_anim in (
        (AGENT_ANIMATION_PROFILE_CYAN, "cyan-roll"),
        (AGENT_ANIMATION_PROFILE_NEON, "neon-roll"),
        (AGENT_ANIMATION_PROFILE_EMBER, "ember-tide"),
        (AGENT_ANIMATION_PROFILE_PURPLE, "purple-tide"),
    ):
        base = AgentMonitorSettings().with_applied_agent_animation_profile(profile_id)
        expected = builtin_animation_program(expected_anim, led_count)
        disabled = base.with_model_colors_enabled(False)
        assert (
            program_for_agent_snapshot(AgentMode.WORKING, (claude,), settings=disabled, led_count=led_count)
            == expected
        )
        assert (
            program_for_agent_snapshot(AgentMode.WORKING, (unknown,), settings=disabled, led_count=led_count)
            == expected
        )
        if profile_id != AGENT_ANIMATION_PROFILE_CYAN:
            assert (
                program_for_agent_snapshot(AgentMode.WORKING, (unknown,), settings=base, led_count=led_count)
                == expected
            )

    custom_settings = AgentMonitorSettings().with_agent_animation(
        AgentMode.WORKING,
        style="custom",
        custom_program="#FF00AA 1s pulse\nrepeat",
    )
    assert (
        program_for_agent_snapshot(AgentMode.WORKING, (unknown,), settings=custom_settings, led_count=led_count)
        == "#FF00AA 1s pulse\nrepeat"
    )


def test_working_sequence_order_is_stable_and_daemon_does_not_rewrite_unchanged(tmp_path):
    now = datetime.now(timezone.utc)
    s_gemini_old = _status(agent_id="g", model="gemini-2.5-pro", updated_at=now - timedelta(seconds=20))
    s_claude_new = _status(agent_id="c", model="claude-opus-4-6", updated_at=now - timedelta(seconds=1))
    s_gemini_new = _status(agent_id="g", model="gemini-2.5-pro", updated_at=now)
    s_claude_old = _status(agent_id="c", model="claude-opus-4-6", updated_at=now - timedelta(seconds=30))

    settings = AgentMonitorSettings()
    prog_a = program_for_agent_snapshot(
        AgentMode.WORKING, (s_gemini_old, s_claude_new), settings=settings, led_count=8,
    )
    prog_b = program_for_agent_snapshot(
        AgentMode.WORKING, (s_claude_old, s_gemini_new), settings=settings, led_count=8,
    )
    assert prog_a == prog_b

    root = tmp_path / "SidePulsePro"
    root.mkdir()
    target = root / "LEDS.LED"
    service = SidePulseService()
    snapshots = iter(
        [
            SimpleNamespace(aggregate=SimpleNamespace(mode=AgentMode.WORKING), statuses=(s_gemini_old, s_claude_new)),
            SimpleNamespace(aggregate=SimpleNamespace(mode=AgentMode.WORKING), statuses=(s_claude_old, s_gemini_new)),
        ]
    )
    service.monitor = SimpleNamespace(snapshot=lambda include_stale=False: next(snapshots))
    service.runtime.devices = [DeviceCandidate(root, target, "test")]
    with (
        patch("sidepulse.service.load_settings", return_value=settings),
        patch("sidepulse.service.write_led_program", return_value=target) as write,
    ):
        service.sync_outputs()
        service.sync_outputs()
    write.assert_called_once()


def test_non_working_states_higher_priorities_dark_hours_battery_and_phone_unchanged(tmp_path):
    settings = AgentMonitorSettings().with_applied_agent_animation_profile(AGENT_ANIMATION_PROFILE_EMBER)
    working_claude = _status(agent_id="c", mode=AgentMode.WORKING, model="claude-opus-4-6")
    waiting = _status(agent_id="w", mode=AgentMode.WAITING_FOR_INPUT, model="gemini-2.5-pro")
    blocked = _status(agent_id="b", mode=AgentMode.BLOCKED_ERROR, model="grok-4")

    # Higher-priority Ask / Error states still win and use their configured animations.
    assert program_for_agent_snapshot(
        AgentMode.WAITING_FOR_INPUT, (waiting, working_claude), settings=settings, led_count=8,
    ) == builtin_animation_program("ember-attention", 8)
    assert program_for_agent_snapshot(
        AgentMode.BLOCKED_ERROR, (blocked, working_claude), settings=settings, led_count=8,
    ) == builtin_animation_program("ember-attention", 8)
    assert program_for_agent_snapshot(
        AgentMode.COMPLETED, (_status(mode=AgentMode.COMPLETED, model="claude-opus-4-6"),), settings=settings, led_count=8,
    ) == builtin_animation_program("ember-complete", 8)
    assert program_for_agent_snapshot(
        AgentMode.IDLE_READY, (), settings=settings, led_count=8,
    ) == builtin_animation_program("ember-idle", 8)

    # Disabling model colors restores the user's configured Working animation.
    disabled = settings.with_model_colors_enabled(False)
    assert program_for_agent_snapshot(
        AgentMode.WORKING, (working_claude,), settings=disabled, led_count=8,
    ) == program_for_agent_mode(
        AgentMode.WORKING,
        led_count=8,
        animation_style=disabled.agent_animation(AgentMode.WORKING).style,
        custom_program=disabled.agent_animation(AgentMode.WORKING).custom_program,
    )

    # Dark Hours and Battery display stay unchanged even when model-colored sessions work.
    root = tmp_path / "SidePulsePro"
    root.mkdir()
    target = root / "LEDS.LED"
    service = SidePulseService()
    service.runtime.devices = [DeviceCandidate(root, target, "test", device_id="pro-1")]
    service.runtime.last_battery_snapshot = BatterySnapshot(percent=85)
    service.monitor = SimpleNamespace(
        snapshot=lambda include_stale=False: SimpleNamespace(
            aggregate=SimpleNamespace(mode=AgentMode.WORKING),
            statuses=(working_claude,),
        )
    )
    with (
        patch(
            "sidepulse.service.load_settings",
            return_value=AgentMonitorSettings(dark_hours=DarkHours(enabled=True)),
        ),
        patch("sidepulse.settings.datetime") as clock,
        patch("sidepulse.service.write_led_program", return_value=target) as write_dark,
    ):
        clock.now.return_value = datetime(2026, 12, 5, 2)
        service.sync_outputs()
    write_dark.assert_called_once_with("off", device_path=target)

    service.last_program_by_target.clear()
    with (
        patch(
            "sidepulse.service.load_settings",
            return_value=AgentMonitorSettings().with_device_display("pro-1", LED_DISPLAY_BATTERY),
        ),
        patch("sidepulse.service.write_led_program", return_value=target) as write_bat,
    ):
        service.sync_outputs()
    assert "#00FF66" in write_bat.call_args.args[0]
    assert "#D97757" not in write_bat.call_args.args[0]

    # Phone protocol omits context and model completely.
    store = ProgramState(publisher="phone-test")
    try:
        report = hook_report(
            "antigravity",
            {"hook_event_name": "PreInvocation", "session_id": "ag-1", "model": "claude-opus-4-6"},
        )
        store.submit(report)
        _, queued = store.pending_events("phone")[-1]
        phone_payload = phone_update(queued)
        assert "context" not in phone_payload
        assert "model" not in json.dumps(phone_payload)
    finally:
        store.close()


def test_t3code_extracts_model_from_sqlite_and_logs_for_antigravity_and_others(tmp_path):
    home = tmp_path / "t3"
    state = ProgramState(publisher="t3-model-test")
    t3 = T3CodeSource(state.submit, env={"T3CODE_HOME": str(home)})
    t3.root.mkdir(parents=True)
    (home / "userdata" / "environment-id").write_text("env-1\n")

    now = time.time()

    def acp_line(at: float, thread: str, provider: str = "antigravity") -> str:
        date = datetime.fromtimestamp(at, timezone.utc).isoformat()
        packet = {
            "event": {
                "kind": "request",
                "provider": provider,
                "threadId": thread,
                "createdAt": date,
                "payload": {"method": "session/prompt", "status": "started"},
            }
        }
        return f"[{date}] NTIVE: {json.dumps(packet)}\n"

    # Antigravity threads running Gemini, Claude, and Grok + a thread with no model.
    for thread, ts in (
        ("th-gemini", now - 10),
        ("th-claude", now - 9),
        ("th-grok", now - 8),
        ("th-unknown", now - 7),
    ):
        (t3.root / f"events.{thread}.log").write_text(acp_line(ts, thread))

    with closing(sqlite3.connect(t3.userdata / "statev2.sqlite")) as db:
        with db:
            db.execute(
                """CREATE TABLE orchestration_v2_projection_threads (
                    thread_id TEXT PRIMARY KEY,
                    title TEXT,
                    payload_json TEXT
                )"""
            )
            db.execute(
                """CREATE TABLE orchestration_v2_projection_runs (
                    run_id TEXT PRIMARY KEY,
                    thread_id TEXT,
                    ordinal INTEGER,
                    payload_json TEXT
                )"""
            )
            db.execute(
                "INSERT INTO orchestration_v2_projection_threads VALUES (?, ?, ?)",
                ("th-gemini", "Gemini Thread", json.dumps({"modelSelection": {"model": "gemini-pro-orchestrator-neon"}})),
            )
            db.execute(
                "INSERT INTO orchestration_v2_projection_threads VALUES (?, ?, ?)",
                ("th-claude", "Claude Thread", json.dumps({"modelSelection": {"model": "gemini-4-neon"}})),
            )
            # Latest run overrides the thread's default selection.
            db.execute(
                "INSERT INTO orchestration_v2_projection_runs VALUES (?, ?, ?, ?)",
                ("run-1", "th-claude", 1, json.dumps({"modelSelection": {"model": "gemini-4-neon"}})),
            )
            db.execute(
                "INSERT INTO orchestration_v2_projection_runs VALUES (?, ?, ?, ?)",
                ("run-2", "th-claude", 2, json.dumps({"modelSelection": {"model": "claude-opus-4-6"}})),
            )
            db.execute(
                "INSERT INTO orchestration_v2_projection_threads VALUES (?, ?, ?)",
                ("th-grok", "Grok Thread", json.dumps({"modelSelection": {"model": "grok-4.6"}})),
            )
            db.execute(
                "INSERT INTO orchestration_v2_projection_threads VALUES (?, ?, ?)",
                ("th-unknown", "No Model Thread", json.dumps({})),
            )

    t3.poll(now=now)
    by_thread = {row.t3_link.rsplit("/", 1)[-1]: row for row in state.statuses()}
    settings = ModelColorSettings()
    assert by_thread["th-gemini"].model == "gemini-pro-orchestrator-neon"
    assert settings.resolve_family(by_thread["th-gemini"].model).family_id == "gemini"
    assert by_thread["th-claude"].model == "claude-opus-4-6"
    assert settings.resolve_family(by_thread["th-claude"].model).family_id == "claude"
    assert by_thread["th-grok"].model == "grok-4.6"
    assert settings.resolve_family(by_thread["th-grok"].model).family_id == "grok"
    assert by_thread["th-unknown"].model is None
    assert settings.resolve_family(by_thread["th-unknown"].model).family_id == "fallback"

    # When Antigravity's native hook omits model, T3's model still survives on the merged session.
    hook = hook_report(
        "antigravity",
        {
            "hook_event_name": "PreToolUse",
            "session_id": "ag-conv-1",
            "tool_name": "view_file",
            "t3_link": by_thread["th-claude"].t3_link,
        },
    )
    state.submit(hook)
    merged = {row.t3_link.rsplit("/", 1)[-1]: row for row in state.statuses()}["th-claude"]
    assert merged.mode == AgentMode.TOOL_RUNNING
    assert merged.model == "claude-opus-4-6"
    state.close()


def test_t3code_native_log_and_legacy_sqlite_model_extraction(tmp_path):
    home = tmp_path / "t3-legacy"
    state = ProgramState(publisher="t3-native")
    t3 = T3CodeSource(state.submit, env={"T3CODE_HOME": str(home)})
    t3.root.mkdir(parents=True)
    (home / "userdata" / "environment-id").write_text("env-2\n")
    now = time.time()

    def native(at: float, provider: str, direction: str, payload: dict) -> str:
        date = datetime.fromtimestamp(at, timezone.utc).isoformat()
        protocol = {"codex": "codex.app-server", "claudeAgent": "claude-agent-sdk.query"}[provider]
        packet = {
            "provider": provider,
            "protocol": protocol,
            "kind": "protocol",
            "event": {"stage": "decoded", "direction": direction, "payload": payload},
        }
        return f"[{date}] NTIVE: {json.dumps(packet)}\n"

    (t3.root / "events.claude-thread.log").write_text(
        native(now - 5, "claudeAgent", "incoming", {"type": "system", "subtype": "init", "session_id": "cl-1", "model": "claude-sonnet-4-6"})
        + native(now - 4, "claudeAgent", "outgoing", {"type": "prompt.offer", "message": "go"})
    )
    (t3.root / "events.codex-thread.log").write_text(
        native(now - 5, "codex", "incoming", {"method": "thread/started", "params": {"thread": {"id": "cx-1", "model": "gpt-5.4"}}})
        + native(now - 4, "codex", "incoming", {"method": "turn/started", "params": {"threadId": "cx-1"}})
    )
    (t3.root / "events.legacy-thread.log").write_text(
        f"[{datetime.fromtimestamp(now - 3, timezone.utc).isoformat()}] CANON: "
        + json.dumps(
            {
                "createdAt": datetime.fromtimestamp(now - 3, timezone.utc).isoformat(),
                "provider": "antigravity",
                "threadId": "legacy-thread",
                "type": "turn.started",
                "payload": {},
            }
        )
        + "\n"
    )
    with closing(sqlite3.connect(t3.userdata / "state.sqlite")) as db:
        with db:
            db.execute("CREATE TABLE projection_threads (thread_id TEXT PRIMARY KEY, title TEXT, model_selection_json TEXT)")
            db.execute(
                "INSERT INTO projection_threads VALUES (?, ?, ?)",
                ("legacy-thread", "Legacy", json.dumps({"model": "grok-4.7"})),
            )

    t3.poll(now=now)
    rows = {row.t3_link.rsplit("/", 1)[-1]: row for row in state.statuses()}
    assert rows["claude-thread"].model == "claude-sonnet-4-6"
    assert rows["codex-thread"].model == "gpt-5.4"
    assert rows["legacy-thread"].model == "grok-4.7"
    state.close()


def test_antigravity_hook_and_transcript_model_resolution(tmp_path, monkeypatch, capsys):
    # 1. Direct model in Antigravity hook payload.
    for raw_model, expected_family in (
        ("claude-opus-4-6", "claude"),
        ("gemini-2.5-pro", "gemini"),
        ("grok-4", "grok"),
    ):
        normalized = normalize_antigravity_payload(
            "PreInvocation",
            {
                "conversationId": "conv-direct",
                "transcriptPath": "/a/antigravity/brain/conv-direct/log",
                "lastUserInput": "hi",
                "model": raw_model,
            },
        )
        assert normalized["model"] == raw_model
        assert ModelColorSettings().resolve_family(normalized["model"]).family_id == expected_family

    # 2. Missing model in hook payload falls back to Antigravity transcript tail.
    brain = tmp_path / ".gemini" / "antigravity" / "brain" / "conv-transcript"
    transcript = brain / ".system_generated" / "logs" / "transcript.jsonl"
    transcript.parent.mkdir(parents=True)
    transcript.write_text(
        json.dumps({"type": "user", "content": "start"}) + "\n"
        + json.dumps({"type": "assistant", "model": "gemini-4-neon"}) + "\n"
        + json.dumps({"type": "assistant", "model": "claude-sonnet-4-6"}) + "\n",
        encoding="utf-8",
    )
    assert model_from_antigravity_transcript(str(brain / "log")) == "claude-sonnet-4-6"

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv("SIDEPULSE_DISABLE_EVENT_SOCKET", raising=False)
    monkeypatch.delenv("T3CODE_THREAD_ID", raising=False)
    monkeypatch.delenv("T3CODE_DESKTOP_HOST_SCOPE", raising=False)
    monkeypatch.delenv("T3CODE_HOME", raising=False)
    state = ProgramState(publisher="ag-test")
    monkeypatch.setattr("sidepulse.program_transport.submit_status", lambda report, **kw: state.submit(report))
    monkeypatch.setattr("sidepulse.hook.write_hook_status_audit", lambda *a, **kw: None)

    try:
        log = tmp_path / "ag.jsonl"
        hook_input = {
            "conversationId": "conv-transcript",
            "workspacePaths": ["/work/app"],
            "transcriptPath": str(brain / "log"),
            "lastUserInput": "Build feature",
        }
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(hook_input)))
        assert hook_log_main("antigravity", log, event="PreInvocation") == 0
        capsys.readouterr()

        row, = DaemonMonitor_from_state(state).statuses
        assert row.provider == "antigravity"
        assert row.model == "claude-sonnet-4-6"
        assert ModelColorSettings().resolve_family(row.model).family_id == "claude"

        # Unknown / absent transcript model leaves model None -> cyan fallback.
        no_model_input = {
            "conversationId": "conv-none",
            "workspacePaths": ["/work/app"],
            "transcriptPath": "/nonexistent/antigravity/brain/conv-none/log",
            "lastUserInput": "Hello",
        }
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(no_model_input)))
        assert hook_log_main("antigravity", log, event="PreInvocation") == 0
        capsys.readouterr()
        none_row = next(r for r in state.statuses() if r.session_id == "conv-none")
        assert none_row.model is None
        assert ModelColorSettings().resolve_family(none_row.model).family_id == "fallback"
    finally:
        state.close()


def DaemonMonitor_from_state(state: ProgramState):
    return ProgramMonitor(state).snapshot()


def test_hook_daemon_bridge_and_transcript_model_propagation(tmp_path):
    # Transcript reader supports Claude, Codex, and Grok JSONL layouts.
    claude_t = tmp_path / "claude.jsonl"
    claude_t.write_text(json.dumps({"type": "assistant", "message": {"model": "claude-opus-4-6"}}) + "\n")
    assert model_from_transcript_file(claude_t) == "claude-opus-4-6"

    codex_t = tmp_path / "codex.jsonl"
    codex_t.write_text(json.dumps({"type": "turn_context", "payload": {"model": "gpt-5.4"}}) + "\n")
    assert model_from_transcript_file(codex_t) == "gpt-5.4"

    grok_t = tmp_path / "grok.jsonl"
    grok_t.write_text(json.dumps({"type": "assistant", "model_id": "grok-4.7-build"}) + "\n")
    assert model_from_transcript_file(grok_t) == "grok-4.7-build"

    # End-to-end hook -> ProgramServer -> DaemonMonitor -> AgentStatus.model.
    state = ProgramState(publisher="e2e-model")
    with tempfile.TemporaryDirectory(prefix="sp-mc-", dir="/tmp") as tmp_dir:
        sock = Path(tmp_dir) / "status.sock"
        server = ProgramServer(state, path=sock)
        server.start()
        try:
            r1 = hook_report(
                "claude",
                {
                    "hook_event_name": "UserPromptSubmit",
                    "session_id": "s-1",
                    "transcript_path": str(claude_t),
                },
            )
            state.submit(r1)
            # Subsequent hook omitting model and transcript_path inherits session's model.
            r2 = hook_report("claude", {"hook_event_name": "PreToolUse", "session_id": "s-1", "tool_name": "Bash"})
            state.submit(r2)
            row, = DaemonMonitor(path=sock).snapshot().statuses
            assert row.model == "claude-opus-4-6"
            assert row.mode == AgentMode.TOOL_RUNNING

            # A different session_id sharing the same t3_link does not inherit the old session's model.
            link = "t3code://threads/env-1/shared-thread"
            state.submit(
                hook_report(
                    "antigravity",
                    {"hook_event_name": "PreInvocation", "session_id": "ag-a", "model": "gemini-2.5-pro", "t3_link": link},
                )
            )
            state.submit(
                hook_report(
                    "antigravity",
                    {"hook_event_name": "PreInvocation", "session_id": "ag-b", "t3_link": link},
                )
            )
            shared_row = next(r for r in DaemonMonitor(path=sock).snapshot().statuses if r.session_id == "ag-b")
            assert shared_row.model is None
        finally:
            server.stop()
            state.close()

    # Herdr & AgentMonitor log files propagate model as well.
    herdr_msg = herdr_agent_report(
        "herdr-" + "a" * 32 + "-" + "b" * 32,
        {"agent": "cursor", "agent_status": "working", "terminal_id": "t1", "model": "grok-4.7"},
    )
    assert herdr_msg["context"]["model"] == "grok-4.7"

    log = tmp_path / "cursor.jsonl"
    log.write_text(
        json.dumps(
            {
                "logged_at": datetime.now(timezone.utc).isoformat(),
                "hook_event_name": "UserPromptSubmit",
                "session_id": "cur-1",
                "model": "claude-sonnet-4-6",
            }
        )
        + "\n"
    )
    snap = AgentMonitor(sources=(SourceSpec("cursor", log),), stale_after_seconds=3600).snapshot()
    assert snap.statuses[0].model == "claude-sonnet-4-6"

    assert extract_model_from_payload({"modelSelection": {"model": "gemini-2.5-flash"}}) == "gemini-2.5-flash"


def test_opencode_plugin_emits_model_when_present_and_omits_when_absent():
    if not node_with_type_stripping():
        pytest.skip("needs Node.js 22.6 or newer")
    reports, _ = run_plugin(
        {
            "ses_m": {"title": "Model session", "model": {"modelID": "claude-opus-4-6"}},
            "ses_plain": {"title": "Plain session"},
        },
        [
            {"id": "e1", "type": "session.execution.started", "data": {"sessionID": "ses_m"}},
            {"id": "e2", "type": "session.execution.started", "data": {"sessionID": "ses_plain"}},
        ],
    )
    assert reports[0]["context"]["model"] == "claude-opus-4-6"
    assert "model" not in reports[1]["context"]


def test_daemon_model_preview_start_stop_timeout_brightness_and_restart_safety(tmp_path, monkeypatch):
    config_file = tmp_path / "settings.json"
    settings = (
        AgentMonitorSettings()
        .with_device_brightness("pro-1", 128, name="Pro", path=str(tmp_path / "Pro"))
        .with_device_brightness("dot-1", 200, name="Dot", path=str(tmp_path / "Dot"))
        .with_device_display("custom-1", LED_DISPLAY_CUSTOM, name="Custom", path=str(tmp_path / "Custom"))
    )
    save_settings(settings, config_file)
    before_bytes = config_file.read_bytes()

    pro_root = tmp_path / "SidePulsePro"
    dot_root = tmp_path / "SidePulseDot"
    custom_root = tmp_path / "SidePulseCustom"
    for folder in (pro_root, dot_root, custom_root):
        folder.mkdir()

    pro_target = pro_root / "LEDS.LED"
    dot_target = dot_root / "LEDS.LED"
    custom_target = custom_root / "LEDS.LED"

    service = SidePulseService()
    service.runtime.devices = [
        DeviceCandidate(pro_root, pro_target, "test", device_id="pro-1", model="SidePulse Pro", led_count=8),
        DeviceCandidate(dot_root, dot_target, "test", device_id="dot-1", model="SidePulse Dot", led_count=2),
        DeviceCandidate(custom_root, custom_target, "test", device_id="custom-1", model="SidePulse Pro", led_count=8),
    ]
    current_mode = [AgentMode.IDLE_READY]
    service.monitor = SimpleNamespace(
        snapshot=lambda include_stale=False: SimpleNamespace(
            aggregate=SimpleNamespace(mode=current_mode[0]),
            statuses=(),
        )
    )

    clock_now = [100.0]
    monkeypatch.setattr("sidepulse.service.time.monotonic", lambda: clock_now[0])

    writes: list[tuple[Path, str]] = []

    def fake_write(program: str, *, device_path: Path | None = None, **_kw) -> Path:
        assert device_path is not None
        writes.append((device_path, program))
        return device_path

    claude = ModelColorSettings().resolve_family("claude-opus-4-6")
    gemini = ModelColorSettings().resolve_family("gemini-2.5-pro")
    prog_8 = working_model_program((claude, gemini), led_count=8, cycle_seconds=2.0, band_leds=4)
    prog_2 = working_model_program((claude, gemini), led_count=2, cycle_seconds=2.0, band_leds=4)

    with (
        patch("sidepulse.service.load_settings", return_value=settings),
        patch("sidepulse.service.write_led_program", side_effect=fake_write),
    ):
        # Start preview: writes brightness-scaled 8-LED to Pro and 2-LED to Dot; skips Custom.
        reply = service.handle_command(
            {
                "v": 1,
                "type": "start_model_preview",
                "program_8": prog_8,
                "program_2": prog_2,
                "duration_seconds": 10.0,
                "label": "Claude / Anthropic + Gemini / Google",
            }
        )
        assert reply["ok"] is True
        assert reply["model_preview"]["active"] is True
        assert reply["model_preview"]["label"] == "Claude / Anthropic + Gemini / Google"
        assert len(writes) == 2
        pro_written = dict(writes)[pro_target]
        dot_written = dict(writes)[dot_target]
        assert pro_written.startswith("brightness 128\n")
        assert "#D97757" in pro_written and "#3186FF" in pro_written
        assert dot_written.startswith("brightness 200\n")
        assert custom_target not in dict(writes)

        # Preview is ephemeral: no sessions, no keep-awake, no phone events, settings file untouched.
        assert service.program_state.statuses() == ()
        service.runtime.last_snapshot = SimpleNamespace(
            aggregate=SimpleNamespace(mode=AgentMode.IDLE_READY, active_count=0),
            statuses=(),
            collected_at=datetime.now(timezone.utc),
        )
        service.runtime.settings = settings
        assert service.runtime.update_agent_awake_request(AgentMode.IDLE_READY) is False
        assert service.runtime.external_hold_active is False
        assert config_file.read_bytes() == before_bytes
        assert SidePulseService().model_preview_status()["active"] is False

        # Stop early returns immediately to live state.
        writes.clear()
        stop_reply = service.handle_command({"v": 1, "type": "stop_model_preview", "reason": "stopped"})
        assert stop_reply["ok"] is True
        assert stop_reply["stopped"] is True
        assert stop_reply["model_preview"]["active"] is False
        assert stop_reply["model_preview"]["end_reason"] == "stopped"
        assert dict(writes)[pro_target].startswith("brightness 128\n")
        assert "roll " not in dict(writes)[pro_target]

        # Start again and let 10s timeout expire automatically.
        writes.clear()
        service.handle_command(
            {
                "v": 1,
                "type": "start_model_preview",
                "program_8": prog_8,
                "program_2": prog_2,
                "duration_seconds": 10.0,
                "label": "Claude / Anthropic",
            }
        )
        writes.clear()
        clock_now[0] += 5.0
        service.sync_outputs()
        assert service.model_preview_status()["active"] is True
        assert writes == []

        clock_now[0] += 5.1
        service.sync_outputs()
        status_after_timeout = service.model_preview_status()
        assert status_after_timeout["active"] is False
        assert status_after_timeout["end_reason"] == "finished"
        assert set(dict(writes)) == {pro_target, dot_target}


def test_daemon_model_preview_live_state_precedence(tmp_path, monkeypatch):
    pro_root = tmp_path / "SidePulsePro"
    pro_root.mkdir()
    pro_target = pro_root / "LEDS.LED"

    service = SidePulseService()
    service.runtime.devices = [
        DeviceCandidate(pro_root, pro_target, "test", device_id="pro-1", model="SidePulse Pro", led_count=8),
    ]
    service.runtime.last_battery_snapshot = BatterySnapshot(percent=80)

    current_mode = [AgentMode.IDLE_READY]
    current_statuses: list[AgentStatus] = []
    current_settings = [AgentMonitorSettings()]
    clock_now = [200.0]

    service.monitor = SimpleNamespace(
        snapshot=lambda include_stale=False: SimpleNamespace(
            aggregate=SimpleNamespace(mode=current_mode[0]),
            statuses=tuple(current_statuses),
        )
    )
    monkeypatch.setattr("sidepulse.service.time.monotonic", lambda: clock_now[0])
    monkeypatch.setattr("sidepulse.service.load_settings", lambda: current_settings[0])

    writes: list[str] = []
    monkeypatch.setattr(
        "sidepulse.service.write_led_program",
        lambda program, device_path=None, **_kw: writes.append(program) or device_path,
    )

    claude = ModelColorSettings().resolve_family("claude-opus-4-6")
    prog_8 = working_model_program((claude,), led_count=8, cycle_seconds=2.0, band_leds=4)
    prog_2 = working_model_program((claude,), led_count=2, cycle_seconds=2.0, band_leds=4)

    def start_preview():
        return service.handle_command(
            {
                "v": 1,
                "type": "start_model_preview",
                "program_8": prog_8,
                "program_2": prog_2,
                "duration_seconds": 10.0,
                "label": "Claude / Anthropic",
            }
        )

    # 1. Idle, Working, Tool Running, Long Task Progress, and Completed do NOT cancel preview.
    start_preview()
    for live_mode, live_statuses in (
        (AgentMode.IDLE_READY, []),
        (AgentMode.WORKING, [_status(mode=AgentMode.WORKING, model="gemini-2.5-pro")]),
        (AgentMode.TOOL_RUNNING, [_status(mode=AgentMode.TOOL_RUNNING, model="gemini-2.5-pro")]),
        (AgentMode.LONG_TASK_PROGRESS, [_status(mode=AgentMode.LONG_TASK_PROGRESS, model="grok-4")]),
        (AgentMode.COMPLETED, [_status(mode=AgentMode.COMPLETED, model="gemini-2.5-pro")]),
    ):
        current_mode[0] = live_mode
        current_statuses[:] = live_statuses
        clock_now[0] += 0.5
        service.sync_outputs()
        assert service.model_preview_status()["active"] is True
        assert service.last_program_by_target[f"file:{pro_target}"] == prog_8

    # 2. Waiting for Input cancels preview permanently (does not resume when returning to Idle).
    current_mode[0] = AgentMode.WAITING_FOR_INPUT
    current_statuses[:] = [_status(mode=AgentMode.WAITING_FOR_INPUT, model="gemini-2.5-pro")]
    service.sync_outputs()
    assert service.model_preview_status()["active"] is False
    assert service.model_preview_status()["end_reason"] == "attention"
    assert service.last_program_by_target[f"file:{pro_target}"] == builtin_animation_program("amber-pulse", 8)
    with pytest.raises(StatusError):
        start_preview()

    current_mode[0] = AgentMode.IDLE_READY
    current_statuses[:] = []
    clock_now[0] += 0.5
    service.sync_outputs()
    assert service.model_preview_status()["active"] is False
    assert service.last_program_by_target[f"file:{pro_target}"] == builtin_animation_program("idle-pulse", 8)

    # 3. Blocked / Error cancels preview permanently and blocks starting one.
    start_preview()
    current_mode[0] = AgentMode.BLOCKED_ERROR
    service.sync_outputs()
    assert service.model_preview_status()["active"] is False
    assert service.model_preview_status()["end_reason"] == "attention"
    with pytest.raises(StatusError):
        start_preview()
    current_mode[0] = AgentMode.IDLE_READY
    service.sync_outputs()
    assert service.model_preview_status()["active"] is False

    # 4. Lid animation and lid-closed hold cancel preview permanently.
    start_preview()
    service.play_lid_animation(LID_ANIMATION_CLOSED)
    assert service.model_preview_status()["active"] is False
    assert service.model_preview_status()["end_reason"] == "lid"
    with pytest.raises(StatusError):
        start_preview()
    clock_now[0] += 5.0
    service.sync_outputs()
    assert service.model_preview_status()["active"] is False

    # 5. Battery preview and Battery display mode cancel preview permanently.
    start_preview()
    service.battery_preview_until = clock_now[0] + 7.0
    service.sync_outputs()
    assert service.model_preview_status()["active"] is False
    assert service.model_preview_status()["end_reason"] == "battery"
    with pytest.raises(StatusError):
        start_preview()
    clock_now[0] += 8.0
    service.sync_outputs()
    assert service.model_preview_status()["active"] is False

    start_preview()
    current_settings[0] = AgentMonitorSettings().with_led_display(LED_DISPLAY_BATTERY)
    service.sync_outputs()
    assert service.model_preview_status()["active"] is False
    assert service.model_preview_status()["end_reason"] == "battery"
    with pytest.raises(StatusError):
        start_preview()
    current_settings[0] = AgentMonitorSettings()

    # 6. Dark Hours cancels preview permanently (does not resume after Dark Hours ends).
    start_preview()
    current_settings[0] = AgentMonitorSettings(dark_hours=DarkHours(enabled=True))
    with patch("sidepulse.settings.datetime") as clock_dt:
        clock_dt.now.return_value = datetime(2026, 12, 5, 2)
        service.sync_outputs()
        assert service.model_preview_status()["active"] is False
        assert service.model_preview_status()["end_reason"] == "dark_hours"
        assert service.last_program_by_target[f"file:{pro_target}"] == "off"
        with pytest.raises(StatusError):
            start_preview()
    current_settings[0] = AgentMonitorSettings()
    service.sync_outputs()
    assert service.model_preview_status()["active"] is False


def test_ipc_model_preview_round_trip(tmp_path):
    service = SidePulseService()
    claude = ModelColorSettings().resolve_family("claude-opus-4-6")
    prog_8 = working_model_program((claude,), led_count=8, cycle_seconds=2.0, band_leds=4)
    prog_2 = working_model_program((claude,), led_count=2, cycle_seconds=2.0, band_leds=4)

    with tempfile.TemporaryDirectory(prefix="sp-prev-", dir="/tmp") as tmp_dir:
        sock = Path(tmp_dir) / "status.sock"
        server = ProgramServer(service.program_state, path=sock, on_command=service.handle_command)
        server.start()
        try:
            with patch("sidepulse.service.load_settings", return_value=AgentMonitorSettings()):
                started = daemon_command(
                    {
                        "type": "start_model_preview",
                        "program_8": prog_8,
                        "program_2": prog_2,
                        "duration_seconds": 10.0,
                        "label": "Claude / Anthropic",
                    },
                    path=sock,
                )
                assert started["ok"] is True
                assert started["model_preview"]["active"] is True

                info = daemon_command({"type": "get_state"}, path=sock)
                assert info["runtime"]["model_preview"]["active"] is True
                assert info["runtime"]["model_preview"]["label"] == "Claude / Anthropic"

                stopped = daemon_command({"type": "stop_model_preview", "reason": "stopped"}, path=sock)
                assert stopped["ok"] is True
                assert stopped["stopped"] is True
                assert stopped["model_preview"]["active"] is False
                assert stopped["model_preview"]["end_reason"] == "stopped"

                after = daemon_command({"type": "get_state"}, path=sock)
                assert after["runtime"]["model_preview"]["active"] is False
                assert after["runtime"]["model_preview"]["end_reason"] == "stopped"
        finally:
            server.stop()
            service.program_state.close()


def test_default_settings_byte_for_byte_identical_to_fo_main_16c4484():
    """Verify gap=0, speed=2.0s, saturation=100% stays byte-for-byte identical to fo/main b9a6220."""
    defaults = default_model_color_families()
    fallback = ModelColorSettings().fallback_family()
    three = ModelColorFamily("three", "Three", ("three",), ("#FF0000", "#00FF00", "#0000FF"))
    ten = tuple(
        ModelColorFamily(
            family_id=f"model-{idx}",
            name=f"Model {idx}",
            matches=(f"model-{idx}",),
            palette=(f"#{(idx * 29) % 256:02X}80FF", "#FFFFFF"),
        )
        for idx in range(10)
    )
    family_sets = [
        ("single:grok", (defaults[0],)),
        ("single:claude", (defaults[1],)),
        ("single:gemini", (defaults[2],)),
        ("single:openai", (defaults[3],)),
        ("single:fallback", (fallback,)),
        ("single:three", (three,)),
        ("multi:claude+gemini", (defaults[1], defaults[2])),
        ("multi:all5", (*defaults, fallback)),
    ] + [(f"multi:ten:{k}", ten[:k]) for k in range(1, 11)]

    records: dict[str, str] = {}
    for label, families in family_sets:
        for led_count in (8, 2):
            for band_leds in range(1, 9):
                for brightness in (255, 128, 64, 0):
                    prog = working_model_program(
                        families,
                        led_count=led_count,
                        cycle_seconds=2.0,
                        band_leds=band_leds,
                        blank_leds=0,
                        saturation_percent=100,
                        brightness=brightness,
                    )
                    records[f"{label}|L={led_count}|N={band_leds}|B={brightness}"] = prog

    assert len(records) == 1152
    assert (
        hashlib.sha256(json.dumps(records, sort_keys=True).encode("utf-8")).hexdigest()
        == "c3cdd7a68535e67ae62d851ed6cb2994c72a3d8d2585bc541cb046b054ff4b5a"
    )
    expected_buckets = {
        "single:": "6c1e2c28c366f3a356af4656f536ac3c70e4c7987d27ed8c26454f63b3221910",
        "multi:claude+gemini": "d39893a92d25ffd5e0991c4b4d52d1379c643a8a9a5bc123f284fbeea64add79",
        "multi:all5": "cccd201cd002c6754c934997cbdc6430b7578ea91b23d167477933e134d810e6",
        "multi:ten:": "bcdad0294bef0a09a7705e9b54c1ffda8a8f4d26611da15b94ec186c796c943f",
    }
    for prefix, expected_sha in expected_buckets.items():
        subset = {k: v for k, v in records.items() if k.startswith(prefix)}
        assert hashlib.sha256(json.dumps(subset, sort_keys=True).encode("utf-8")).hexdigest() == expected_sha

    assert records["single:claude|L=8|N=4|B=255"] == (
        "#D97757 #D97757 #FAF9F5 #FAF9F5\nroll 2000ms linear\nrepeat"
    )
    assert records["single:fallback|L=8|N=4|B=128"] == (
        "brightness 128\n#00E5FF #00E5FF #00E5FF #00E5FF\nroll 2000ms linear\nrepeat"
    )
    assert records["multi:claude+gemini|L=8|N=4|B=255"] == (
        "off 160ms cosine\n"
        "#D97757 #D97757 #FAF9F5 #FAF9F5 160ms cosine\n"
        "roll 1680ms linear\n"
        "off 160ms cosine\n"
        "#3186FF #FC413D #FBBC04 #00B95C 160ms cosine\n"
        "roll 1680ms linear\n"
        "repeat"
    )


def test_color_saturation_applies_globally_preserves_achromatics_and_brightness():
    custom_family = ModelColorFamily("custom", "Custom", ("custom-*",), ("#FF2244", "#22DD88"))
    all_families = (*default_model_color_families(), custom_family, ModelColorSettings().fallback_family())

    # White, silvers, and off stay bit-for-bit identical at every saturation percentage.
    for pct in (0, 25, 50, 75, 100):
        for achromatic in ("#FFFFFF", "#C8C8C8", "#D0D0D0", "#000000"):
            assert adjust_hex_saturation(achromatic, pct) == achromatic

    # Built-in chromatic colors, custom palette, and cyan fallback follow 100% -> 50% -> 0%.
    for family in all_families:
        for hex_color in family.palette:
            assert adjust_hex_saturation(hex_color, 100) == hex_color
            rgb100 = _hex_to_rgb(hex_color)
            rgb50 = _hex_to_rgb(adjust_hex_saturation(hex_color, 50))
            rgb0 = _hex_to_rgb(adjust_hex_saturation(hex_color, 0))
            # 0% is always neutral gray without crushing bright colors to black.
            assert rgb0[0] == rgb0[1] == rgb0[2]
            if max(rgb100) > 0:
                assert rgb0[0] > 0
            spread100 = max(rgb100) - min(rgb100)
            spread50 = max(rgb50) - min(rgb50)
            spread0 = max(rgb0) - min(rgb0)
            assert spread0 == 0
            if spread100 > 5:
                assert 0 < spread50 < spread100

    # Saturation propagates through program_for_agent_snapshot for built-ins, custom, and cyan fallback
    # on Pro (8), Dot (2), and Notch, while keeping brightness scaling intact.
    for model_id, sample_color in (
        ("claude-opus-4-6", "#D97757"),
        ("gemini-2.5-pro", "#3186FF"),
        ("custom-v1", "#FF2244"),
        (None, "#00E5FF"),
    ):
        gray_hex = adjust_hex_saturation(sample_color, 0)
        pale_hex = adjust_hex_saturation(sample_color, 50)
        for led_count in (8, 2):
            base_settings = AgentMonitorSettings(
                model_colors=ModelColorSettings(
                    families=(custom_family, *default_model_color_families()),
                    saturation_percent=0,
                )
            )
            prog0 = program_for_agent_snapshot(
                AgentMode.WORKING,
                (_status(model=model_id),),
                settings=base_settings,
                led_count=led_count,
                brightness=128,
            )
            assert prog0.startswith("brightness 128\n")
            assert gray_hex in prog0
            assert sample_color not in prog0

            settings50 = base_settings.with_model_color_saturation_percent(50)
            prog50 = program_for_agent_snapshot(
                AgentMode.WORKING,
                (_status(model=model_id),),
                settings=settings50,
                led_count=led_count,
                brightness=128,
            )
            assert prog50.startswith("brightness 128\n")
            assert pale_hex in prog50

            ctrl = _wasm_controller(led_count)
            assert ctrl.parse(prog0, 0).ok
            frames = [ctrl.step(ms) for ms in range(0, 2001, 100)]
            for fr in frames:
                for r, g, b in fr:
                    if max(r, g, b) > 0:
                        assert max(r, g, b) - min(r, g, b) <= 2

    # Notch tone-mapping preserves neutral grays at 0% saturation.
    LED_CORE_BOOST, blended_led_color_at_x, tone_mapped_led_color = _notch_helpers()

    ctrl8 = _wasm_controller(8)
    fallback_gray_prog = working_model_program(
        (ModelColorSettings().fallback_family(),),
        led_count=8,
        saturation_percent=0,
    )
    assert ctrl8.parse(fallback_gray_prog, 0).ok
    pixels = ctrl8.step(0)
    rgba = [(r / 255.0, g / 255.0, b / 255.0, max(r, g, b) / 255.0) for r, g, b in pixels]
    for idx in range(8):
        blended = blended_led_color_at_x(rgba, (idx + 0.5) * 10.0, 10.0)
        mapped = tone_mapped_led_color(*blended, boost=LED_CORE_BOOST, alpha_scale=0.92)
        assert abs(mapped[0] - mapped[1]) < 1e-6 and abs(mapped[1] - mapped[2]) < 1e-6


def _sample_program(
    controller,
    program: str,
    *,
    timestamps: Sequence[int],
) -> dict[int, list[tuple[int, int, int]]]:
    """Reset, parse, and monotonically sample ``controller`` at sorted ``timestamps``."""
    controller.reset(0)
    parsed = controller.parse(program, 0)
    assert parsed.ok, (parsed, program)
    return {ms: controller.step(ms) for ms in timestamps}


def _dark_runs_from_samples(
    frames: dict[int, list[tuple[int, int, int]]],
    *,
    start_after_ms: int = 20,
) -> list[tuple[int, int]]:
    """Return ``(start_ms, end_ms)`` spans where every LED in the sampled frame is dark."""
    runs: list[tuple[int, int]] = []
    cur_start: int | None = None
    cur_end: int | None = None
    for ms in sorted(frames):
        if ms <= start_after_ms:
            continue
        if all(max(rgb) == 0 for rgb in frames[ms]):
            if cur_start is None:
                cur_start = ms
                cur_end = ms
            else:
                cur_end = ms
        elif cur_start is not None:
            assert cur_end is not None
            runs.append((cur_start, cur_end))
            cur_start = None
            cur_end = None
    if cur_start is not None:
        assert cur_end is not None
        runs.append((cur_start, cur_end))
    return runs


def _detect_lap_period_ms(
    frames: dict[int, list[tuple[int, int, int]]],
    *,
    expected_ms: float,
    step_ms: int,
    anchor_ms: int = 40,
) -> int:
    """Measure the repeating lap period around ``expected_ms`` via L1 frame matching."""
    anchor = frames[anchor_ms]
    target_ms = anchor_ms + expected_ms
    low = max(anchor_ms + step_ms, int(round(target_ms * 0.75)))
    low = ((low + step_ms - 1) // step_ms) * step_ms
    high = int(round(target_ms * 1.25))
    best_ms = -1
    best_err = float("inf")
    for ms in range(low, high + 1, step_ms):
        if ms not in frames:
            continue
        err = sum(_rgb_l1(a, b) for a, b in zip(anchor, frames[ms]))
        if err < best_err:
            best_err = err
            best_ms = ms
    assert best_ms > anchor_ms and best_err <= 24 * len(anchor), (
        f"Could not match lap around {expected_ms}ms: best={best_ms}ms err={best_err}"
    )
    return best_ms - anchor_ms


def _first_frame_offset_ms(prog: str) -> int:
    first = next(
        (
            line.strip()
            for line in prog.splitlines()
            if line.strip() and not line.strip().startswith("brightness ")
        ),
        "",
    )
    return 0 if "linear" in first else 17


def test_traveling_blank_gap_on_pro_dot_and_notch():
    LED_CORE_BOOST, blended_led_color_at_x, tone_mapped_led_color = _notch_helpers()

    defaults = default_model_color_families()
    claude = defaults[1]
    fallback = ModelColorSettings().fallback_family()
    rainbow = ModelColorFamily(
        "rainbow",
        "Rainbow",
        ("rainbow",),
        ("#FF0000", "#FF7700", "#FFFF00", "#00FF00", "#00FFFF", "#0000FF", "#7700FF", "#FF00FF"),
    )

    ctrl8 = _wasm_controller(8)
    # 1. Claude at band 4 with gaps 0, 1, 2, 4, 8 (plus 12, 24) on Pro (8) and Notch (8).
    for gap in (0, 1, 2, 4, 8, 12, 24):
        prog = working_model_program(
            (claude,),
            led_count=8,
            cycle_seconds=2.0,
            band_leds=4,
            blank_leds=gap,
        )
        assert len(prog.encode("utf-8")) <= MAX_LED_BYTES
        assert len(prog.splitlines()) <= MAX_LED_LINES
        validate_led_text(prog)
        assert "pulse" not in prog
        assert " none" not in prog

        period_ms = 2000 if gap == 0 else (4 + gap) * 250
        step_offset = _first_frame_offset_ms(prog)
        lap_period = period_ms + step_offset
        sample_ts = sorted(
            set(range(0, period_ms * 2 + 200, 5))
            | {
                lap * lap_period + step_offset + k * 250
                for lap in (0, 1)
                for k in range((8 if gap == 0 else (4 + gap)) + 1)
            }
        )
        frames = _sample_program(ctrl8, prog, timestamps=sample_ts)

        # Every LED visits both lit and dark as the band + dark gap travel together.
        for led_idx in range(8):
            assert any(max(frames[ms][led_idx]) > 0 for ms in sample_ts), (gap, led_idx)
            assert any(max(frames[ms][led_idx]) == 0 for ms in sample_ts), (gap, led_idx)

        dark_runs = _dark_runs_from_samples(frames, start_after_ms=20)
        if gap < 8:
            # Never blacks out the whole strip when gap < device LED count!
            assert dark_runs == [], f"Unexpected full-strip blackout for Pro gap={gap}: {dark_runs}\n{prog}"
            # At exact 250ms step instants across two laps, verify exact dark count N (or min(N)).
            if gap > 0:
                step_dark_counts = [
                    sum(
                        1
                        for rgb in frames[lap * lap_period + step_offset + k * 250]
                        if max(rgb) == 0
                    )
                    for lap in (0, 1)
                    for k in range(4 + gap)
                ]
                assert all(c > 0 for c in step_dark_counts), (gap, step_dark_counts)
                assert all(c < 8 for c in step_dark_counts), (gap, step_dark_counts)
                if gap in (1, 2):
                    # On an 8-LED window with period 4+gap, at least 1 or 2 copies of the gap are visible.
                    assert min(step_dark_counts) >= gap, (gap, step_dark_counts)
                elif gap == 4:
                    assert set(step_dark_counts) == {4}, step_dark_counts

            # Notch tone-mapping sees moving dark spacing and never goes completely dark.
            notch_steps = 8 if gap == 0 else (4 + gap)
            notch_frames = []
            for k in range(notch_steps):
                px = frames[step_offset + k * 250]
                rgba = [(r / 255.0, g / 255.0, b / 255.0, max(r, g, b) / 255.0) for r, g, b in px]
                notch = [
                    tone_mapped_led_color(
                        *blended_led_color_at_x(rgba, (idx + 0.5) * 10.0, 10.0),
                        boost=LED_CORE_BOOST,
                        alpha_scale=0.92,
                    )
                    for idx in range(8)
                ]
                assert any(px_n[3] > 0.2 for px_n in notch), (gap, k, notch)
                notch_frames.append(notch)
            # Each Notch slot darkens significantly as the traveling gap passes over it.
            for idx in range(8):
                alphas = [fr[idx][3] for fr in notch_frames]
                assert max(alphas) - min(alphas) > 0.25, (gap, idx, alphas)
        elif gap == 8:
            # Brief all-dark moment as the 8-LED dark run fills the 8-LED Pro (not a 2s blackout!).
            assert dark_runs, f"Expected brief all-dark instant for gap=8 on Pro\n{prog}"
            max_dark = max(end - start for start, end in dark_runs)
            assert max_dark <= 80, f"Gap 8 blackout too long ({max_dark}ms): {dark_runs}\n{prog}"
            assert any(
                all(
                    tone_mapped_led_color(
                        *blended_led_color_at_x([(0.0, 0.0, 0.0, 0.0)] * 8, (idx + 0.5) * 10.0, 10.0),
                        boost=LED_CORE_BOOST,
                        alpha_scale=0.92,
                    )
                    == (0.0, 0.0, 0.0, 0.0)
                    for idx in range(8)
                )
                for _ in [0]
            )
        else:
            # Gap > 8: extended all-dark stretch scales as (gap - 8) * 250ms.
            assert dark_runs, (gap, prog)
            max_dark = max(end - start + 5 for start, end in dark_runs)
            assert abs(max_dark - (gap - 8) * 250) <= 100, (gap, max_dark, dark_runs)

    # Other built-in + fallback + rainbow families on Pro with gaps 1, 4, 8, 12, 24.
    for fam in (defaults[0], defaults[2], defaults[3], fallback, rainbow):
        for band_leds in (1, 4, 8):
            for gap in (1, 4, 8, 12, 24):
                prog = working_model_program(
                    (fam,), led_count=8, cycle_seconds=2.0, band_leds=band_leds, blank_leds=gap,
                )
                validate_led_text(prog)
                assert "pulse" not in prog and " none" not in prog
                period_ms = (band_leds + gap) * 250
                sample_ts = sorted(
                    set(range(0, period_ms * 2 + 200, 10))
                    | {17 + k * 250 for k in range((period_ms * 2) // 250 + 1)}
                )
                frames = _sample_program(ctrl8, prog, timestamps=sample_ts)
                dark_runs = _dark_runs_from_samples(frames, start_after_ms=20)
                if gap < 8:
                    assert dark_runs == [], (fam.family_id, band_leds, gap, prog)
                elif gap > 8:
                    assert dark_runs, (fam.family_id, band_leds, gap, prog)
                    max_dark = max(end - start + 10 for start, end in dark_runs)
                    assert abs(max_dark - (gap - 8) * 250) <= 120, (fam.family_id, band_leds, gap, max_dark)

    # 2. Claude at band 4 with gaps 0, 1, 2, 4, 8 (and 24) on Dot (2 LEDs).
    ctrl2 = _wasm_controller(2)
    for gap in (0, 1, 2, 4, 8, 24):
        prog2 = working_model_program(
            (claude,), led_count=2, cycle_seconds=2.0, band_leds=4, blank_leds=gap,
        )
        assert len(prog2.encode("utf-8")) <= MAX_LED_BYTES
        assert len(prog2.splitlines()) <= MAX_LED_LINES
        validate_led_text(prog2)
        assert "pulse" not in prog2 and " none" not in prog2

        period_ms = 2000 if gap == 0 else (2 + gap) * 250
        step_offset = _first_frame_offset_ms(prog2)
        sample_ts = sorted(
            set(range(0, period_ms * 2 + 200, 5))
            | {step_offset + k * 250 for k in range((period_ms * 2) // 250 + 1)}
        )
        frames2 = _sample_program(ctrl2, prog2, timestamps=sample_ts)
        dark_runs2 = _dark_runs_from_samples(frames2, start_after_ms=20)
        if gap == 0:
            assert dark_runs2 == []
        elif gap == 1:
            assert dark_runs2 == [], f"Dot gap=1 should never black out both LEDs\n{prog2}"
            for led_idx in (0, 1):
                assert any(max(frames2[ms][led_idx]) > 0 for ms in sample_ts)
                assert any(max(frames2[ms][led_idx]) == 0 for ms in sample_ts)
        elif gap == 2:
            assert dark_runs2, f"Expected brief all-dark moment for Dot gap=2\n{prog2}"
            max_dark2 = max(end - start for start, end in dark_runs2)
            assert max_dark2 <= 80, (max_dark2, dark_runs2)
        else:
            assert dark_runs2, (gap, prog2)
            max_dark2 = max(end - start + 5 for start, end in dark_runs2)
            assert abs(max_dark2 - (gap - 2) * 250) <= 100, (gap, max_dark2, dark_runs2)


def test_gap_motion_is_as_smooth_as_gap_0():
    claude = default_model_color_families()[1]
    ctrl8 = _wasm_controller(8)

    def pro_smoothness(prog: str, period_ms: int) -> tuple[int, float]:
        t_offset = _first_frame_offset_ms(prog)
        ts = list(range(0, 4001, 10))
        frames = _sample_program(ctrl8, prog, timestamps=ts)
        max_delta = 0
        for idx in range(1, len(ts)):
            if ts[idx] <= 30:
                continue
            f0, f1 = frames[ts[idx - 1]], frames[ts[idx]]
            for led in range(8):
                for ch in range(3):
                    max_delta = max(max_delta, abs(f1[led][ch] - f0[led][ch]))

        max_lin_dev = 0.0
        steps_in_lap = min(8, period_ms // 250)
        step_ts = []
        for k in range(steps_in_lap):
            ta = t_offset + k * 250
            tb = ta + 250
            tm = (ta + tb) // 2
            step_ts.extend((ta, tm, tb))
        lin_frames = _sample_program(ctrl8, prog, timestamps=sorted(set(step_ts)))
        for k in range(steps_in_lap):
            ta = t_offset + k * 250
            tb = ta + 250
            tm = (ta + tb) // 2
            fa, fm, fb = lin_frames[ta], lin_frames[tm], lin_frames[tb]
            for led in range(8):
                for ch in range(3):
                    mid_expected = 0.5 * (fa[led][ch] + fb[led][ch])
                    max_lin_dev = max(max_lin_dev, abs(fm[led][ch] - mid_expected))
        return max_delta, max_lin_dev

    prog0 = working_model_program((claude,), led_count=8, cycle_seconds=2.0, band_leds=4, blank_leds=0)
    gap0_delta, gap0_dev = pro_smoothness(prog0, 2000)
    assert gap0_delta <= 12

    for gap in (1, 2, 4, 8):
        prog = working_model_program((claude,), led_count=8, cycle_seconds=2.0, band_leds=4, blank_leds=gap)
        assert "pulse" not in prog and " none" not in prog
        # Every timed color transition line explicitly uses linear easing (never CSS default ease).
        for line in prog.splitlines():
            stripped = line.strip()
            if stripped in {"off", "repeat"} or "ms" not in stripped and "s" not in stripped:
                continue
            if stripped.startswith("off ") and ";" not in stripped:
                continue
            if "roll " in stripped or re.search(r"(?<![a-z0-9])(ms|s)\b", stripped):
                assert "linear" in stripped, (gap, stripped)
        delta, lin_dev = pro_smoothness(prog, (4 + gap) * 250)
        assert delta <= gap0_delta + 2, (gap, delta, gap0_delta)
        assert lin_dev <= gap0_dev + 2.0, (gap, lin_dev, gap0_dev)
        assert lin_dev <= 5.0, (gap, lin_dev)

    # Dot (2 LEDs) gaps 1, 2, 4, 8 also transition linearly without ease lurches.
    ctrl2 = _wasm_controller(2)
    for gap in (1, 2, 4, 8):
        prog2 = working_model_program((claude,), led_count=2, cycle_seconds=2.0, band_leds=4, blank_leds=gap)
        assert "pulse" not in prog2 and " none" not in prog2 and "linear" in prog2
        ts2 = list(range(0, 3001, 10))
        frames2 = _sample_program(ctrl2, prog2, timestamps=ts2)
        max_delta2 = max(
            abs(frames2[ts2[i]][led][ch] - frames2[ts2[i - 1]][led][ch])
            for i in range(1, len(ts2))
            if ts2[i] > 30
            for led in range(2)
            for ch in range(3)
        )
        assert max_delta2 <= 14, (gap, max_delta2)


def test_gap_exit_test_skips_when_objc_or_javascriptcore_unavailable(monkeypatch):
    # 1. Missing objc / virtual_device skips cleanly instead of raising ModuleNotFoundError.
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "sidepulse.virtual_device", None)
        with pytest.raises(pytest.skip.Exception):
            test_traveling_blank_gap_on_pro_dot_and_notch()

    # 2. Unavailable JavaScriptCore skips cleanly instead of failing.
    from sidepulse import led_wasm

    fake_vd = SimpleNamespace(
        LED_CORE_BOOST=1.0,
        blended_led_color_at_x=lambda *_a, **_kw: (0.0, 0.0, 0.0, 0.0),
        tone_mapped_led_color=lambda *_a, **_kw: (0.0, 0.0, 0.0, 0.0),
    )
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "sidepulse.virtual_device", fake_vd)
        def raise_unavailable(self, led_count=8, wasm_bytes=None):
            raise led_wasm.LedWasmUnavailableError("JavaScriptCore is unavailable.")
        m.setattr(led_wasm.SdLedWasmController, "__init__", raise_unavailable)
        with pytest.raises(pytest.skip.Exception):
            test_traveling_blank_gap_on_pro_dot_and_notch()


def test_speed_is_independent_of_gap_and_no_duplicate_setting():
    settings = ModelColorSettings()
    assert settings.cycle_seconds == DEFAULT_MODEL_CYCLE_SECONDS == 2.0
    as_dict = settings.to_dict()
    assert "cycle_seconds" in as_dict
    assert not any(
        k in as_dict for k in ("speed", "speed_seconds", "lap_seconds")
    )

    assert normalize_model_cycle_seconds(0.1) == MIN_MODEL_CYCLE_SECONDS == 0.5
    assert normalize_model_cycle_seconds(99.0) == MAX_MODEL_CYCLE_SECONDS == 30.0
    for invalid in (None, True, False, "2.5", float("nan"), float("inf")):
        assert normalize_model_cycle_seconds(invalid) == 2.0

    claude = settings.resolve_family("claude-opus-4-6")

    # Gap 0 continuous ring: period matches cycle_seconds on Pro.
    ctrl8 = _wasm_controller(8)
    for cyc in (1.0, 2.0, 4.0):
        prog0 = working_model_program(
            (claude,), led_count=8, cycle_seconds=cyc, band_leds=4, blank_leds=0
        )
        ctrl8.reset(0)
        assert ctrl8.parse(prog0, 0).ok
        rises: list[int] = []
        prev_lit = max(ctrl8.step(0)[0]) > 0
        for ms in range(10, int(cyc * 2500), 10):
            lit0 = max(ctrl8.step(ms)[0]) > 0
            if lit0 and not prev_lit:
                rises.append(ms)
            prev_lit = lit0
        assert len(rises) >= 2, (cyc, rises)
        assert abs((rises[1] - rises[0]) - round(cyc * 1000)) <= 60

    # Gap >= 1 on Pro: per-LED travel rate stays invariant at cycle_seconds / 8 across all gaps,
    # while full lap period grows linearly with (band + gap).
    for cyc in (1.0, 2.0, 4.0):
        per_led_ms = cyc * 1000.0 / 8.0
        for gap in (1, 2, 4, 8, 12, 24):
            prog = working_model_program(
                (claude,), led_count=8, cycle_seconds=cyc, band_leds=4, blank_leds=gap
            )
            validate_led_text(prog)
            assert "pulse" not in prog
            expected_period_ms = round((4 + gap) * per_led_ms)
            ts = list(range(0, round(expected_period_ms * 2.2) + 200, 5))
            frames = _sample_program(ctrl8, prog, timestamps=ts)
            measured_period = _detect_lap_period_ms(
                frames, expected_ms=expected_period_ms, step_ms=5, anchor_ms=40
            )
            assert abs(measured_period - expected_period_ms) <= 80, (
                cyc, gap, measured_period, expected_period_ms
            )

            # Track falling edge of blue channel (#FAF9F5 -> #D97757/#000000) across adjacent LEDs.
            falls: dict[int, int] = {}
            prev_hi = [True] * 8
            for ms in ts:
                fr = frames[ms]
                for idx in range(8):
                    hi = fr[idx][2] >= 160
                    if prev_hi[idx] and not hi and idx not in falls and ms > 30:
                        falls[idx] = ms
                    prev_hi[idx] = hi
            assert len(falls) == 8, (cyc, gap, falls)
            for idx in range(7):
                lag = (falls[idx + 1] - falls[idx]) % measured_period
                assert abs(lag - per_led_ms) <= 35, (cyc, gap, idx, lag, per_led_ms)

    # Gap >= 1 on Dot (2 LEDs): per-LED travel rate stays invariant at cycle_seconds / 8
    # (250ms/LED at 2.0s), while full lap grows linearly with (2 + gap).
    ctrl2 = _wasm_controller(2)
    for cyc in (1.0, 2.0, 4.0):
        per_led_ms = cyc * 1000.0 / 8.0
        for gap in (1, 2, 4, 8, 24):
            prog2 = working_model_program(
                (claude,), led_count=2, cycle_seconds=cyc, band_leds=4, blank_leds=gap
            )
            validate_led_text(prog2)
            assert "pulse" not in prog2
            expected_period_ms = round((2 + gap) * per_led_ms)
            ts2 = list(range(0, round(expected_period_ms * 2.2) + 200, 5))
            frames2 = _sample_program(ctrl2, prog2, timestamps=ts2)
            measured_period2 = _detect_lap_period_ms(
                frames2, expected_ms=expected_period_ms, step_ms=5, anchor_ms=40
            )
            assert abs(measured_period2 - expected_period_ms) <= 80, (
                cyc, gap, measured_period2, expected_period_ms
            )

            falls2: dict[int, int] = {}
            prev_hi2 = [True, True]
            for ms in ts2:
                fr = frames2[ms]
                for idx in (0, 1):
                    hi = fr[idx][2] >= 160
                    if prev_hi2[idx] and not hi and idx not in falls2 and ms > 30:
                        falls2[idx] = ms
                    prev_hi2[idx] = hi
            assert len(falls2) == 2, (cyc, gap, falls2)
            lag2 = (falls2[1] - falls2[0]) % measured_period2
            assert abs(lag2 - per_led_ms) <= 35, (cyc, gap, lag2, per_led_ms)


@pytest.mark.parametrize("led_count", [8, 2])
def test_multi_model_with_saturation_blank_gap_and_speed_turns_without_mixing(led_count):
    statuses = (
        _status(agent_id="g1", mode=AgentMode.WORKING, model="gemini-2.5-pro"),
        _status(agent_id="c1", mode=AgentMode.LONG_TASK_PROGRESS, model="claude-sonnet-4"),
    )
    claude_pale = _hex_to_rgb(adjust_hex_saturation("#D97757", 50))
    gemini_blue_pale = _hex_to_rgb(adjust_hex_saturation("#3186FF", 50))
    gemini_green_pale = _hex_to_rgb(adjust_hex_saturation("#00B95C", 50))
    ctrl = _wasm_controller(led_count)

    # 1. Small traveling gap (gap < led_count): never blacks out, desaturated colors travel smoothly.
    small_gap = 2 if led_count == 8 else 1
    small_settings = AgentMonitorSettings(
        model_colors=ModelColorSettings(
            cycle_seconds=2.0,
            band_leds=4,
            blank_leds=small_gap,
            saturation_percent=50,
        )
    )
    prog_small = program_for_agent_snapshot(
        AgentMode.WORKING, statuses, settings=small_settings, led_count=led_count
    )
    validate_led_text(prog_small)
    assert "pulse" not in prog_small and " none" not in prog_small
    assert adjust_hex_saturation("#D97757", 50) in prog_small
    assert adjust_hex_saturation("#3186FF", 50) in prog_small
    assert "#D97757" not in prog_small and "#3186FF" not in prog_small

    small_ts = sorted(set(range(0, 4001, 10)) | {17 + k * 250 for k in range(16)})
    small_frames = _sample_program(ctrl, prog_small, timestamps=small_ts)
    assert _dark_runs_from_samples(small_frames, start_after_ms=20) == []
    for target in (claude_pale, gemini_blue_pale):
        for led_idx in range(led_count):
            assert any(
                _rgb_l1(small_frames[ms][led_idx], target) <= 15 for ms in small_ts
            ), (led_count, led_idx, target)
    for led_idx in range(led_count):
        assert any(max(small_frames[ms][led_idx]) == 0 for ms in small_ts)

    # 2. Long gap (gap=12 > led_count): full (12 - L) * 250ms dark stretch separates turns without mixing.
    long_settings = AgentMonitorSettings(
        model_colors=ModelColorSettings(
            cycle_seconds=2.0,
            band_leds=4,
            blank_leds=12,
            saturation_percent=50,
        )
    )
    prog_long = program_for_agent_snapshot(
        AgentMode.WORKING, statuses, settings=long_settings, led_count=led_count
    )
    validate_led_text(prog_long)
    assert "pulse" not in prog_long and " none" not in prog_long
    assert adjust_hex_saturation("#D97757", 50) in prog_long
    assert adjust_hex_saturation("#3186FF", 50) in prog_long
    assert "#D97757" not in prog_long and "#3186FF" not in prog_long

    max_ms = 9000 if led_count == 8 else 7500
    long_frames = _sample_program(ctrl, prog_long, timestamps=list(range(0, max_ms + 1, 10)))
    dark_runs = _dark_runs_from_samples(long_frames, start_after_ms=20)
    assert len(dark_runs) >= 2, (led_count, dark_runs)
    expected_dark = (12 - led_count) * 250
    for start, end in dark_runs[:2]:
        assert abs((end - start + 10) - expected_dark) <= 80, (led_count, start, end, expected_dark)

    claude_hi_pale = _hex_to_rgb(adjust_hex_saturation("#FAF9F5", 50))
    gemini_red_pale = _hex_to_rgb(adjust_hex_saturation("#FC413D", 50))
    gemini_yellow_pale = _hex_to_rgb(adjust_hex_saturation("#FBBC04", 50))

    def hit_in_window(target: tuple[int, int, int], start_ms: int, end_ms: int) -> bool:
        return any(
            _rgb_l1(rgb, target) <= 15
            for ms in range(start_ms, end_ms + 1, 10)
            if ms in long_frames
            for rgb in long_frames[ms]
        )

    t1_end = dark_runs[0][0]
    t2_start, t2_end = dark_runs[0][1], dark_runs[1][0]
    assert hit_in_window(claude_pale, 0, t1_end)
    assert hit_in_window(claude_hi_pale, 0, t1_end)
    for g_color in (gemini_blue_pale, gemini_red_pale, gemini_yellow_pale, gemini_green_pale):
        assert not hit_in_window(g_color, 0, t1_end)

    assert hit_in_window(gemini_blue_pale, t2_start, t2_end)
    assert hit_in_window(gemini_green_pale, t2_start, t2_end)
    assert not hit_in_window(claude_pale, t2_start, t2_end)


def test_multi_model_with_gap_travels_not_pulses_across_typical_and_narrow_bands():
    builtins = default_model_color_families()
    all_five = (*builtins, ModelColorSettings().fallback_family())
    ten = tuple(
        ModelColorFamily(
            family_id=f"model-{idx}",
            name=f"Model {idx}",
            matches=(f"model-{idx}",),
            palette=(f"#{(idx * 29) % 256:02X}80FF", "#FFFFFF"),
        )
        for idx in range(10)
    )

    # 1. Typical & extended cases (2, 3, 4 built-ins at default band=4 across gaps 1..24 on Pro & Dot)
    # fit within 512B/20L, keep all families in config order (dropping trailing 4th family only on
    # extreme 8-LED gaps >= 9 to avoid permanently dark LEDs), and travel with zero pulse/none.
    def _kept_prefix_count(prog: str, items: Sequence[ModelColorFamily]) -> int:
        kept = 0
        search_from = 0
        for fam in items:
            pos = prog.find(fam.palette[0], search_from)
            if pos < 0:
                break
            kept += 1
            search_from = pos + len(fam.palette[0])
        # Once a prefix stops, later distinct family colors must not appear out of order.
        for skipped in items[kept:]:
            distinct = [color for color in skipped.palette if color != "#FFFFFF"]
            for color in distinct:
                assert color not in prog, (skipped.family_id, color, prog)
        return kept

    for led_count in (8, 2):
        for n_fams in (2, 3, 4):
            subset = builtins[:n_fams]
            for blank_leds in range(1, 25):
                for brightness in (255, 128):
                    prog = working_model_program(
                        subset,
                        led_count=led_count,
                        cycle_seconds=2.0,
                        band_leds=4,
                        blank_leds=blank_leds,
                        brightness=brightness,
                    )
                    assert len(prog.encode("utf-8")) <= MAX_LED_BYTES
                    assert len(prog.splitlines()) <= MAX_LED_LINES
                    validate_led_text(prog)
                    assert "pulse" not in prog and " none" not in prog
                    kept = _kept_prefix_count(prog, subset)
                    if led_count == 8 and n_fams == 4 and blank_leds >= 9:
                        assert kept >= 3, (led_count, n_fams, blank_leds, kept, prog)
                    else:
                        assert kept == n_fams, (led_count, n_fams, blank_leds, kept, prog)

    # 2. Narrow bands (2@1, 3@1..2, 4@1..2) also travel cleanly within budget with full LED coverage.
    for led_count in (8, 2):
        for n_fams, bands in ((2, (1,)), (3, (1, 2)), (4, (1, 2))):
            subset = builtins[:n_fams]
            for band_leds in bands:
                for blank_leds in (1, 4, 12, 24):
                    prog = working_model_program(
                        subset,
                        led_count=led_count,
                        cycle_seconds=2.0,
                        band_leds=band_leds,
                        blank_leds=blank_leds,
                        brightness=128,
                    )
                    assert len(prog.encode("utf-8")) <= MAX_LED_BYTES
                    assert len(prog.splitlines()) <= MAX_LED_LINES
                    validate_led_text(prog)
                    assert "pulse" not in prog and " none" not in prog
                    assert subset[0].palette[0] in prog
                    kept = _kept_prefix_count(prog, subset)
                    if led_count == 2 or blank_leds == 1:
                        assert kept == n_fams, (led_count, n_fams, band_leds, blank_leds, kept, prog)
                    else:
                        assert kept >= 1

    # 3. WASM verification for 2, 3, and 4 built-in families at band=4 with gaps 1, 2, 4, 8, 12, 24 on Pro & Dot.
    controllers = {
        8: _optional_wasm_controller(8),
        2: _optional_wasm_controller(2),
    }
    if controllers[8] is not None and controllers[2] is not None:
        for led_count in (8, 2):
            ctrl = controllers[led_count]
            for n_fams in (2, 3, 4):
                subset = builtins[:n_fams]
                for blank_leds in (1, 2, 4, 8, 12, 24):
                    prog = working_model_program(
                        subset,
                        led_count=led_count,
                        cycle_seconds=2.0,
                        band_leds=4,
                        blank_leds=blank_leds,
                    )
                    kept_count = _kept_prefix_count(prog, subset)
                    if blank_leds <= 8 or led_count == 2 or n_fams < 4:
                        assert kept_count == n_fams, (led_count, n_fams, blank_leds, kept_count, prog)
                    else:
                        assert kept_count >= 3, (led_count, n_fams, blank_leds, kept_count, prog)

                    max_ms = kept_count * ((4 + blank_leds) * 250) + 1500
                    step_ts = sorted(
                        set(range(0, max_ms + 1, 10))
                        | {17 + k * 250 for k in range(max_ms // 250 + 1)}
                    )
                    frames = _sample_program(ctrl, prog, timestamps=step_ts)
                    dark_runs = _dark_runs_from_samples(frames, start_after_ms=20)
                    for led_idx in range(led_count):
                        assert any(max(frames[ms][led_idx]) > 0 for ms in step_ts), (
                            led_count, n_fams, blank_leds, led_idx, prog
                        )
                        assert any(max(frames[ms][led_idx]) == 0 for ms in step_ts), (
                            led_count, n_fams, blank_leds, led_idx, prog
                        )
                    if blank_leds < led_count:
                        assert dark_runs == [], (led_count, n_fams, blank_leds, dark_runs, prog)
                    elif blank_leds == led_count:
                        assert dark_runs, (led_count, n_fams, blank_leds, prog)
                        max_dark = max(end - start for start, end in dark_runs)
                        assert max_dark <= 80, (led_count, n_fams, blank_leds, max_dark)
                    else:
                        assert len(dark_runs) >= kept_count, (led_count, n_fams, blank_leds, dark_runs)
                        expected_dark = (blank_leds - led_count) * 250
                        for start, end in dark_runs[:kept_count]:
                            assert abs((end - start + 10) - expected_dark) <= 100, (
                                led_count, n_fams, blank_leds, start, end, expected_dark
                            )

    # 4. Documented budget fallbacks:
    # - 4-color Gemini single family at gap 8 uses coarser stride-2 linear steps (0.5s linear).
    gemini_gap8 = working_model_program(
        (builtins[2],), led_count=8, cycle_seconds=2.0, band_leds=4, blank_leds=8, brightness=128
    )
    assert len(gemini_gap8.encode("utf-8")) <= MAX_LED_BYTES
    assert len(gemini_gap8.splitlines()) <= MAX_LED_LINES
    assert "0.5s linear" in gemini_gap8
    assert "pulse" not in gemini_gap8

    # - 4 built-in families at gap 24 on Pro drops the trailing 4th family (OpenAI) cleanly so
    #   Grok, Claude, and Gemini keep full 4-LED bands (stride-4 linear) and light every LED 0..7.
    four_gap24 = working_model_program(
        builtins, led_count=8, cycle_seconds=2.0, band_leds=4, blank_leds=24, brightness=128
    )
    assert len(four_gap24.encode("utf-8")) <= MAX_LED_BYTES
    assert len(four_gap24.splitlines()) <= MAX_LED_LINES
    assert "1s linear" in four_gap24
    assert _kept_prefix_count(four_gap24, builtins) == 3
    for color in builtins[2].palette:
        assert color in four_gap24
    assert builtins[3].palette[1] not in four_gap24

    # - Extreme budgets (5 and 10 families, including 30s + gap 24 + brightness 128):
    #   stays <=512B/20L, zero pulse/none, preserves contiguous config-order prefix starting at family 0.
    for group in (all_five, ten):
        for led_count in (8, 2):
            for cyc, gap in ((2.0, 4), (30.0, 24)):
                prog = working_model_program(
                    group,
                    led_count=led_count,
                    cycle_seconds=cyc,
                    band_leds=4,
                    blank_leds=gap,
                    brightness=128,
                )
                assert len(prog.encode("utf-8")) <= MAX_LED_BYTES
                assert len(prog.splitlines()) <= MAX_LED_LINES
                validate_led_text(prog)
                assert "pulse" not in prog and " none" not in prog
                assert group[0].palette[0] in prog
                if controllers[led_count] is not None:
                    controllers[led_count].reset(0)
                    assert controllers[led_count].parse(prog, 0).ok, prog


def test_stage6_worst_case_hardware_limits_and_single_family_fidelity():
    controllers = {
        8: _optional_wasm_controller(8),
        2: _optional_wasm_controller(2),
    }
    ten = tuple(
        ModelColorFamily(
            family_id=f"model-{idx}",
            name=f"Model {idx}",
            matches=(f"model-{idx}",),
            palette=(f"#{(idx * 29) % 256:02X}80FF", "#FFFFFF"),
        )
        for idx in range(10)
    )
    rainbow = ModelColorFamily(
        "rainbow",
        "Rainbow",
        ("rainbow",),
        ("#FF0000", "#FF7700", "#FFFF00", "#00FF00", "#00FFFF", "#0000FF", "#7700FF", "#FF00FF"),
    )

    # Single-model 8-color custom rainbow honors every allowed setting in full (no pulse fallback).
    for led_count in (8, 2):
        ctrl = controllers[led_count]
        for band_leds in range(1, 9):
            for blank_leds in (0, 1, 24):
                for cycle_seconds in (0.5, 30.0):
                    for saturation in (0, 50, 100):
                        for brightness in (255, 128):
                            prog = working_model_program(
                                (rainbow,),
                                led_count=led_count,
                                cycle_seconds=cycle_seconds,
                                band_leds=band_leds,
                                blank_leds=blank_leds,
                                saturation_percent=saturation,
                                brightness=brightness,
                            )
                            assert len(prog.encode("utf-8")) <= MAX_LED_BYTES
                            assert len(prog.splitlines()) <= MAX_LED_LINES
                            assert "pulse" not in prog
                            validate_led_text(prog)
                            if ctrl is not None:
                                ctrl.reset(0)
                                assert ctrl.parse(prog, 0).ok

    # Multi-family worst cases (1..10 families, clamp extremes, dimmed brightness): always travel.
    for led_count in (8, 2):
        ctrl = controllers[led_count]
        for family_count in (1, 2, 3, 4, 5, 10):
            for band_leds in range(1, 9):
                for blank_leds in (0, 1, 8, 24):
                    for cycle_seconds in (0.5, 2.0, 30.0):
                        for saturation in (0, 50, 100):
                            for brightness in (255, 128):
                                prog = working_model_program(
                                    ten[:family_count],
                                    led_count=led_count,
                                    cycle_seconds=cycle_seconds,
                                    band_leds=band_leds,
                                    blank_leds=blank_leds,
                                    saturation_percent=saturation,
                                    brightness=brightness,
                                )
                                assert len(prog.encode("utf-8")) <= MAX_LED_BYTES
                                assert len(prog.splitlines()) <= MAX_LED_LINES
                                assert "pulse" not in prog
                                validate_led_text(prog)
                                if ctrl is not None:
                                    ctrl.reset(0)
                                    assert ctrl.parse(prog, 0).ok
                                # First family in config order is always kept; trailing families drop last.
                                expected_first = adjust_hex_saturation(ten[0].palette[0], saturation)
                                assert expected_first in prog
                                if saturation == 100:
                                    kept_positions = [
                                        prog.find(fam.palette[0])
                                        for fam in ten[:family_count]
                                        if fam.palette[0] in prog
                                    ]
                                    assert kept_positions == sorted(kept_positions)


def test_stage6_settings_persistence_backward_compat_and_invalid_recovery(tmp_path):
    path = tmp_path / "settings.json"
    external_holds = ExternalHoldSettings(
        processes=(ProcessHoldSource(pattern="pytest", match="command", enabled=True),),
        files=(FileHoldSource(path="/tmp/build.lock", max_age_seconds=60.0, enabled=True),),
        poll_interval_seconds=12.0,
    )
    original = AgentMonitorSettings(
        sleep_prevention_policy=SLEEP_PREVENTION_ALWAYS,
        sleep_prevention_grace_seconds=420.0,
        sleep_prevention_min_battery_percent=35.0,
        sleep_prevention_external_holds=external_holds,
        dark_hours=DarkHours(enabled=True, start_minute=120, end_minute=300),
        model_colors=ModelColorSettings(
            enabled=True,
            cycle_seconds=4.5,
            band_leds=6,
            blank_leds=12,
            saturation_percent=40,
            fallback=("#112233",),
        ),
    )
    save_settings(original, path)
    loaded = load_settings(path)
    assert loaded.model_colors == original.model_colors
    assert loaded.sleep_prevention_policy == SLEEP_PREVENTION_ALWAYS
    assert loaded.sleep_prevention_grace_seconds == 420.0
    assert loaded.sleep_prevention_min_battery_percent == 35.0
    assert loaded.sleep_prevention_external_holds == external_holds
    assert loaded.dark_hours == original.dark_hours

    # Backward compatibility: legacy Stage 5 JSON without blank_leds / saturation_percent defaults cleanly.
    path.write_text(
        json.dumps(
            {
                "sleep_prevention_policy": "always",
                "sleep_prevention": {"grace_seconds": 300.0},
                "model_colors": {
                    "enabled": True,
                    "cycle_seconds": 3.0,
                    "band_leds": 5,
                    "fallback": ["#00E5FF"],
                },
            }
        ),
        encoding="utf-8",
    )
    legacy = load_settings(path)
    assert legacy.model_colors.blank_leds == DEFAULT_MODEL_BLANK_LEDS == 0
    assert legacy.model_colors.saturation_percent == DEFAULT_MODEL_SATURATION_PERCENT == 100
    assert legacy.model_colors.cycle_seconds == 3.0
    assert legacy.model_colors.band_leds == 5
    assert legacy.sleep_prevention_policy == "always"
    assert legacy.sleep_prevention_grace_seconds == 300.0

    # Wrongly typed, non-finite, and out-of-range values recover cleanly.
    assert normalize_model_blank_leds(-5) == MIN_MODEL_BLANK_LEDS == 0
    assert normalize_model_blank_leds(999) == MAX_MODEL_BLANK_LEDS == 24
    assert normalize_model_saturation_percent(-10) == MIN_MODEL_SATURATION_PERCENT == 0
    assert normalize_model_saturation_percent(150) == MAX_MODEL_SATURATION_PERCENT == 100
    for bad in (None, True, False, "bad", [], {}, float("nan"), float("inf")):
        assert normalize_model_blank_leds(bad) == 0
        assert normalize_model_saturation_percent(bad) == 100

    for bad_blank, expected_blank in (
        ("oops", 0),
        (True, 0),
        (None, 0),
        ([], 0),
        (-3, 0),
        (50, 24),
    ):
        path.write_text(
            json.dumps({"model_colors": {"blank_leds": bad_blank, "saturation_percent": "bad"}}),
            encoding="utf-8",
        )
        recovered = load_settings(path).model_colors
        assert recovered.blank_leds == expected_blank
        assert recovered.saturation_percent == 100

    path.write_text(
        json.dumps({"model_colors": {"blank_leds": 10, "saturation_percent": 180}}),
        encoding="utf-8",
    )
    clamped = load_settings(path).model_colors
    assert clamped.blank_leds == 10
    assert clamped.saturation_percent == 100

    # Strict editor parser validation.
    valid_json = json.dumps([f.to_dict() for f in default_model_color_families()])
    parsed = parse_model_colors_editor_input(
        enabled=True,
        cycle_text="2.5",
        band_leds_text="5",
        blank_leds_text="30",
        saturation_percent=45,
        fallback_text="#00E5FF",
        families_json=valid_json,
    )
    assert parsed.blank_leds == 24
    assert parsed.saturation_percent == 45

    for bad_blank in ("2.5", "abc", True):
        with pytest.raises(ValueError):
            parse_model_colors_editor_input(
                enabled=True,
                cycle_text="2",
                blank_leds_text=bad_blank,
                saturation_percent=50,
                fallback_text="#00E5FF",
                families_json=valid_json,
            )

    for bad_sat in ("abc", "nan", True):
        with pytest.raises(ValueError):
            parse_model_colors_editor_input(
                enabled=True,
                cycle_text="2",
                blank_leds_text="0",
                saturation_percent=bad_sat,
                fallback_text="#00E5FF",
                families_json=valid_json,
            )
