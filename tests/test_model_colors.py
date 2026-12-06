from __future__ import annotations

import io
import json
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
from sidepulse.device_writer import DeviceCandidate, validate_led_text
from sidepulse.herdr import _agent_report as herdr_agent_report
from sidepulse.hook import hook_log_main
from sidepulse.led_status import (
    builtin_animation_program,
    program_for_agent_mode,
    program_for_agent_snapshot,
)
from sidepulse.model_colors import (
    DEFAULT_MODEL_CYCLE_SECONDS,
    ModelColorFamily,
    ModelColorSettings,
    default_model_color_families,
    extract_model_from_payload,
    model_from_antigravity_transcript,
    model_from_transcript_file,
    parse_model_colors_editor_input,
    working_model_program,
)
from sidepulse.models import AgentMode, AgentStatus
from sidepulse.program_adapter import hook_report
from sidepulse.program_presentation import DaemonMonitor, ProgramMonitor
from sidepulse.program_status import ProgramState, phone_update
from sidepulse.program_transport import ProgramServer
from sidepulse.service import SidePulseService
from sidepulse.settings import (
    AGENT_ANIMATION_PROFILE_EMBER,
    AgentMonitorSettings,
    DarkHours,
    LED_DISPLAY_BATTERY,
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
    family = settings.resolve_family(model)
    assert family.family_id == expected_id
    assert family.palette == expected_palette


def test_model_colors_settings_round_trip_and_editor_validation(tmp_path):
    path = tmp_path / "settings.json"
    custom = ModelColorSettings(
        enabled=True,
        cycle_seconds=3.5,
        fallback=("#112233",),
        families=(
            ModelColorFamily("custom-ai", "Custom AI", ("custom-*",), ("#AA00FF", "#00FFAA")),
            *default_model_color_families(),
        ),
    )
    save_settings(AgentMonitorSettings(model_colors=custom), path)
    loaded = load_settings(path)
    assert loaded.model_colors == custom
    assert loaded.model_colors.resolve_family("custom-v1").family_id == "custom-ai"

    # Malformed settings recover cleanly.
    path.write_text(json.dumps({"model_colors": {"enabled": "nope", "cycle_seconds": -5, "fallback": ["bad"]}}))
    recovered = load_settings(path).model_colors
    assert recovered.enabled is True
    assert recovered.cycle_seconds == 0.5
    assert recovered.fallback == ("#00E5FF",)
    assert recovered.families == default_model_color_families()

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
    assert dict_loaded.resolve_family("llama-3.3").palette == ("#FF8800",)

    # Strict editor validation rejects bad inputs.
    valid_json = json.dumps([f.to_dict() for f in default_model_color_families()])
    parsed = parse_model_colors_editor_input(
        enabled=False,
        cycle_text="1.5",
        fallback_text="#00e5ff",
        families_json=valid_json,
    )
    assert parsed.enabled is False
    assert parsed.cycle_seconds == 1.5
    assert parsed.fallback == ("#00E5FF",)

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
    validate_led_text(program)
    scaled = program_for_agent_snapshot(
        AgentMode.TOOL_RUNNING,
        statuses,
        settings=settings,
        led_count=led_count,
        brightness=128,
    )
    validate_led_text(scaled)
    for color in expected_palette:
        assert color in program

    controller = _wasm_controller(led_count)
    parsed = controller.parse(program, 0)
    assert parsed.ok, parsed
    sampled = [controller.step(ms) for ms in range(0, 2200, 40)]
    non_black = [rgb for frame in sampled for rgb in frame if max(rgb) > 0]
    assert non_black
    # Verify every expected palette color lights up cleanly during a single pass.
    for hex_color in expected_palette:
        target = _hex_to_rgb(hex_color)
        assert any(
            sum(abs(a - b) for a, b in zip(rgb, target)) <= 12
            for rgb in non_black
        ), f"{hex_color} did not appear in {led_count}-LED pass for {model}"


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
    validate_led_text(program)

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
    if led_count == 2:
        assert all(max(rgb) == 0 for rgb in frames[2000])
        assert all(max(rgb) == 0 for rgb in frames[4000])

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

    # On 8 LEDs, off 160ms cosine closes pass 1 cleanly at t=2160 before pass 2 opens; same at t=4160.
    pass1 = seen_in_window(160, 2000)
    pass2 = seen_in_window(2160, 4000)
    pass3 = seen_in_window(4160, 6000)

    assert pass1 and pass1 <= set(claude_refs), f"Expected only Claude in pass 1, got {pass1}"
    assert "claude" in pass1
    assert pass2 and pass2 <= set(gemini_refs), f"Expected only Gemini in pass 2, got {pass2}"
    assert set(gemini_refs) <= pass2, f"Expected all 4 Gemini colors on {led_count} LEDs, got {pass2}"
    assert pass3 and pass3 <= set(claude_refs), f"Expected repeat back to Claude in pass 3, got {pass3}"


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
def test_many_working_families_stay_within_hardware_limits(led_count):
    many = tuple(
        ModelColorFamily(
            family_id=f"model-{idx}",
            name=f"Model {idx}",
            matches=(f"model-{idx}",),
            palette=(f"#{(idx * 29) % 256:02X}80FF", "#FFFFFF"),
        )
        for idx in range(10)
    )
    program = working_model_program(many, led_count=led_count, cycle_seconds=2.0, brightness=128)
    validate_led_text(program)
    controller = _wasm_controller(led_count)
    assert controller.parse(program, 0).ok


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
