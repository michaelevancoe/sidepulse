from __future__ import annotations

import signal
import time
import math
from pathlib import Path
import sys
import threading

from .battery import program_for_battery
from .daemon_runtime import DaemonRuntime
from .device_writer import DeviceWriteError, write_led_program, normalize_led_text, validate_led_text
from .led_status import apply_brightness, led_count_for_target, program_for_agent_mode, program_for_agent_snapshot
from .model_colors import DEFAULT_MODEL_PREVIEW_SECONDS, MAX_MODEL_PREVIEW_SECONDS
from .models import AgentMode
from .relay import (
    RelayConfig,
    listen_for_status_updates,
    load_relay_config,
)
from .settings import (
    LED_DISPLAY_AGENT,
    LED_DISPLAY_BATTERY,
    LED_DISPLAY_CUSTOM,
    LID_ANIMATION_CLOSED,
    LID_ANIMATION_OPEN,
    load_settings,
)


SERVICE_POLL_SECONDS = 1.0


class SidePulseService:
    def __init__(self, *, poll_seconds: float = SERVICE_POLL_SECONDS) -> None:
        self.poll_seconds = poll_seconds
        self.stop_event = threading.Event()
        from .program_status import ProgramState
        from .program_transport import ProgramServer, ProgramRelay
        from .program_presentation import ProgramMonitor
        from .t3_scanner import T3Scanner
        self.program_state = ProgramState()
        self.program_server = ProgramServer(self.program_state, on_command=self.handle_command)
        self.monitor = ProgramMonitor(self.program_state)
        self.t3code = T3Scanner(self.program_state, self.program_server.path)
        self.program_relay = ProgramRelay(self.program_state)
        self.receiver_stop: threading.Event | None = None
        self.receiver_thread: threading.Thread | None = None
        self.receiver_signature: tuple[str, str] | None = None
        self.last_program_by_target: dict[str, str] = {}
        self.output_errors: dict[str, str] = {}
        self.output_lock = threading.RLock()
        self.outputs_enabled = True
        self.keep_awake_enabled = True
        self.ui_pause_until = 0.0
        self.manual_pause_until = 0.0
        self.battery_preview_until = 0.0
        self.animation_until = 0.0
        self.model_preview_program_8: str | None = None
        self.model_preview_program_2: str | None = None
        self.model_preview_until = 0.0
        self.model_preview_label = ""
        self.model_preview_end_reason = ""
        self.model_preview_id = 0
        self.runtime = DaemonRuntime(self)

    def run(self) -> int:
        self.install_signal_handlers()
        try:
            self.runtime.start()
            from .program_status import StatusError
            while not self.stop_event.is_set():
                try:
                    # Establish destination cursors before accepting the first hook.
                    self.program_relay.sync(wait=False)
                    self.program_server.start()
                    break
                except (OSError, StatusError) as exc:
                    self.program_server.stop()
                    print(f"sidepulse service: status socket unavailable, retrying: {exc}", file=sys.stderr)
                    self.stop_event.wait(1)
            if self.stop_event.is_set():
                return 0
            self.program_relay.start()
            from .herdr_remote import monitor_remote_herdr
            threading.Thread(
                target=monitor_remote_herdr, args=(self.stop_event, self.program_state.submit),
                daemon=True, name="SidePulse Herdr",
            ).start()
            while not self.stop_event.is_set():
                if not self.program_server.running:
                    self.program_server.stop()
                    try:
                        self.program_server.start()
                    except (OSError, StatusError) as exc:
                        print(f"sidepulse service: status socket recovery failed: {exc}", file=sys.stderr)
                config = load_relay_config()
                self.sync_receiver(config)
                try:
                    self.program_state.check_tool_waits()
                    self.runtime.poll()
                except Exception as exc:
                    print(f"sidepulse service: runtime update failed: {exc}", file=sys.stderr)
                try:
                    self.t3code.sync(load_settings().t3code_enabled)
                except OSError as exc:
                    print(f"sidepulse service: T3 Code scanner failed: {exc}", file=sys.stderr)
                try:
                    self.sync_outputs()
                except Exception as exc:
                    print(f"sidepulse service: output update failed: {exc}", file=sys.stderr)
                self.stop_event.wait(self.poll_seconds)
        finally:
            self.stop_event.set()
            try:
                self.t3code.close()
                self.stop_receiver()
                self.program_server.stop()
                self.program_relay.stop()
            finally:
                self.runtime.close()
        return 0

    def stop(self) -> None:
        self.stop_event.set()

    def install_signal_handlers(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        for signum in (signal.SIGINT, signal.SIGTERM):
            signal.signal(signum, lambda _signum, _frame: self.stop())

    def sync_receiver(self, config: RelayConfig) -> None:
        signature = (
            config.server,
            config.receiver_channel,
        ) if config.receives_events else None
        if signature == self.receiver_signature and (signature is None or
                self.receiver_thread is not None and self.receiver_thread.is_alive()):
            return
        self.stop_receiver()
        self.receiver_signature = signature
        if signature is None:
            return
        stop = threading.Event()
        thread = threading.Thread(
            target=listen_for_status_updates,
            args=(config, stop, lambda update: self.handle_remote_status(config, update)),
            daemon=True,
        )
        self.receiver_stop = stop
        self.receiver_thread = thread
        thread.start()

    def stop_receiver(self) -> None:
        if self.receiver_stop is not None:
            self.receiver_stop.set()
        self.receiver_stop = None
        self.receiver_thread = None
        self.receiver_signature = None

    def handle_remote_status(self, config: RelayConfig, snapshot: dict) -> None:
        from .program_transport import sender_identity
        # A retiring listener must not restore state after the link is changed.
        if self.receiver_signature != (config.server, config.receiver_channel):
            return
        self.program_state.receive_update(sender_identity(config.server, config.receiver_channel), snapshot)

    def _has_model_preview(self) -> bool:
        return bool(
            self.model_preview_until > 0.0
            and self.model_preview_program_8
            and self.model_preview_program_2
        )

    def _clear_model_preview(self, reason: str) -> bool:
        was_active = self._has_model_preview()
        self.model_preview_program_8 = None
        self.model_preview_program_2 = None
        self.model_preview_until = 0.0
        self.model_preview_label = ""
        if was_active:
            self.model_preview_end_reason = reason
        return was_active

    def cancel_model_preview(self, reason: str = "stopped") -> bool:
        with self.output_lock:
            return self._clear_model_preview(reason)

    def model_preview_status(self, now: float | None = None) -> dict[str, object]:
        current = time.monotonic() if now is None else now
        active = self._has_model_preview() and current < self.model_preview_until
        remaining = max(0.0, self.model_preview_until - current) if active else 0.0
        return {
            "active": active,
            "id": self.model_preview_id,
            "label": self.model_preview_label if active else "",
            "remaining_seconds": round(remaining, 2),
            "end_reason": "" if active else self.model_preview_end_reason,
        }

    def _battery_display_blocks_preview(self, settings) -> bool:
        has_agent_display = any(
            settings.display_for_device(candidate.device_id or str(candidate.root.expanduser()))
            == LED_DISPLAY_AGENT
            for candidate in self.runtime.devices
        ) or (
            settings.virtual_status_device_enabled
            and settings.display_for_device("virtual:status-bar") == LED_DISPLAY_AGENT
        )
        if has_agent_display:
            return False
        if settings.led_display == LED_DISPLAY_BATTERY:
            return True
        return any(
            settings.display_for_device(candidate.device_id or str(candidate.root.expanduser()))
            == LED_DISPLAY_BATTERY
            for candidate in self.runtime.devices
        )

    def sync_outputs(self) -> None:
        with self.output_lock:
            self._sync_outputs()

    def _sync_outputs(self) -> None:
        connected = {candidate.device_id or str(candidate.root.expanduser()) for candidate in self.runtime.devices}
        self.output_errors = {key: error for key, error in self.output_errors.items() if key in connected}
        now = time.monotonic()
        if not self.outputs_enabled:
            self._clear_model_preview("outputs_disabled")
            return
        if now < self.ui_pause_until:
            self._clear_model_preview("paused")
            return
        settings = load_settings()
        dark_hours = settings.dark_hours.is_active()
        if dark_hours:
            # The scheduled output supersedes a preview or held lid animation.
            self._clear_model_preview("dark_hours")
            self.manual_pause_until = self.animation_until = 0.0
            self.runtime.lid_closed_led_hold_active = False
        elif now < self.animation_until:
            self._clear_model_preview("lid")
            return
        elif self.runtime.lid_closed_led_hold_active:
            if self.runtime.should_hold_lid_closed_led_state():
                self._clear_model_preview("lid")
                return
            self.runtime.lid_closed_led_hold_active = False
        elif now < self.manual_pause_until:
            return
        snapshot = self.monitor.snapshot(include_stale=False)
        mode = snapshot.aggregate.mode
        lights_out = dark_hours and not settings.dark_hours.allows_alert(mode)
        battery = self.runtime.last_battery_snapshot

        if self._has_model_preview():
            if now >= self.model_preview_until:
                self._clear_model_preview("finished")
            elif mode in {AgentMode.WAITING_FOR_INPUT, AgentMode.BLOCKED_ERROR}:
                self._clear_model_preview("attention")
            elif now < self.battery_preview_until or self._battery_display_blocks_preview(settings):
                self._clear_model_preview("battery")
        preview_active = self._has_model_preview() and not dark_hours

        active_targets: set[str] = set()
        for candidate in self.runtime.devices:
            device_id = candidate.device_id or str(candidate.root.expanduser())
            display = settings.display_for_device(device_id)
            if display == LED_DISPLAY_CUSTOM:
                continue
            show_battery = display == LED_DISPLAY_BATTERY or now < self.battery_preview_until
            target_led_count = led_count_for_target(candidate.target)
            target_brightness = settings.brightness_for_device(device_id)
            if lights_out:
                program = "off"
            elif not dark_hours and show_battery and battery is not None:
                program = program_for_battery(
                    battery,
                    led_count=target_led_count,
                    brightness=target_brightness,
                )
            elif preview_active:
                preview_base = (
                    self.model_preview_program_2
                    if target_led_count == 2
                    else self.model_preview_program_8
                )
                try:
                    program = apply_brightness(preview_base, target_brightness)
                except DeviceWriteError as exc:
                    self.output_errors[device_id] = str(exc)
                    continue
            else:
                try:
                    program = program_for_agent_snapshot(
                        mode,
                        getattr(snapshot, "statuses", ()),
                        settings=settings,
                        led_count=target_led_count,
                        brightness=target_brightness,
                    )
                except DeviceWriteError as exc:
                    self.output_errors[device_id] = str(exc)
                    continue
            key = f"file:{candidate.target}"
            active_targets.add(key)
            if self.last_program_by_target.get(key) == program:
                continue
            try:
                write_led_program(program, device_path=candidate.target)
            except Exception as exc:
                self.output_errors[device_id] = str(exc)
                print(f"sidepulse service: device write failed: {exc}", file=sys.stderr)
                continue
            self.output_errors.pop(device_id, None)
            self.last_program_by_target[key] = program

        for key in set(self.last_program_by_target) - active_targets:
            self.last_program_by_target.pop(key, None)

    def play_lid_animation(self, kind, *, program=None, duration=None):
        if kind not in (LID_ANIMATION_CLOSED, LID_ANIMATION_OPEN):
            from .program_status import StatusError
            raise StatusError('Invalid lid animation')
        if program is not None:
            if not isinstance(program, str):
                raise ValueError('Invalid animation program')
            program = normalize_led_text(program)
            validate_led_text(program)
            if type(duration) not in (int, float) or not math.isfinite(duration) or not 0 < duration <= 3600:
                raise ValueError('Invalid animation duration')
        with self.output_lock:
            self._clear_model_preview("lid")
            if not self.outputs_enabled or time.monotonic() < max(self.ui_pause_until, self.manual_pause_until):
                return
            settings = load_settings()
            if settings.dark_hours.is_active():
                return
            animation = settings.lid_animation(kind)
            # Lid presets and custom profiles share the configured animation state.
            from .settings import ANIMATION_STATE_LID_CLOSED, ANIMATION_STATE_LID_OPEN
            from .models import AgentMode
            state = ANIMATION_STATE_LID_CLOSED if kind == LID_ANIMATION_CLOSED else ANIMATION_STATE_LID_OPEN
            selected = settings.agent_animation(state)
            if program is None:
                from .settings import AGENT_ANIMATION_LID_CLOSED, AGENT_ANIMATION_LID_OPEN, default_lid_animation
                duration = animation.duration_seconds
                if settings.agent_animation_id(state) in (AGENT_ANIMATION_LID_CLOSED, AGENT_ANIMATION_LID_OPEN):
                    duration = default_lid_animation(kind).duration_seconds
            for candidate in self.runtime.devices:
                device_id = candidate.device_id or str(candidate.root.expanduser())
                if settings.display_for_device(device_id) == LED_DISPLAY_CUSTOM:
                    continue
                try:
                    device_program = apply_brightness(program, settings.brightness_for_device(device_id)) if program is not None else program_for_agent_mode(AgentMode.IDLE_READY,
                        led_count=led_count_for_target(candidate.target),
                        brightness=settings.brightness_for_device(device_id),
                        animation_style=selected.style, custom_program=selected.custom_program)
                    write_led_program(device_program, device_path=candidate.target)
                    self.last_program_by_target.pop(f'file:{candidate.target}', None)
                except Exception as exc:
                    self.output_errors[device_id] = str(exc)
            self.animation_until = time.monotonic() + duration + 0.15


    def handle_command(self, command):
        from .program_status import StatusError
        if type(command.get('v')) is not int or command['v'] != 1:
            raise StatusError('Unsupported protocol version')
        def duration(name, default=0.0):
            value = command.get(name, default)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 3600:
                raise StatusError('Invalid output control duration')
            return value
        kind = command.get('type')
        from .t3_scanner import COMMANDS
        if kind in COMMANDS:
            return self.t3code.handle_command(command)
        if kind == 'service_stop':
            self.stop()
            return {'ok': True}
        if kind == 'output_info':
            return {'output_errors': dict(self.output_errors), 'outputs_enabled': self.outputs_enabled,
                    'devices': [{**vars(device), 'root': str(device.root), 'target': str(device.target)} for device in self.runtime.devices],
                    'runtime': {**self.runtime.view, 'keep_awake_enabled': self.keep_awake_enabled,
                        'battery_preview_until': self.battery_preview_until,
                        'animation_until': self.animation_until,
                        'lid_closed_led_hold_active': self.runtime.lid_closed_led_hold_active,
                        'model_preview': self.model_preview_status(),
                        't3code': self.t3code.diagnostics()}}
        with self.output_lock:
            if kind == 'output_control':
                enabled = command.get('enabled', self.outputs_enabled)
                if type(enabled) is not bool:
                    raise StatusError('Invalid output enabled value')
                pause = duration('pause_seconds')
                preview = duration('battery_preview_seconds')
                keep_awake = command.get('keep_awake_enabled', self.keep_awake_enabled)
                if type(keep_awake) is not bool:
                    raise StatusError('Invalid keep awake enabled value')
                self.outputs_enabled = enabled
                self.keep_awake_enabled = keep_awake
                if 'pause_seconds' in command:
                    self.ui_pause_until = time.monotonic() + pause
                    if pause > 0:
                        self._clear_model_preview('paused')
                if 'battery_preview_seconds' in command:
                    self.battery_preview_until = time.monotonic() + preview
                    if preview > 0:
                        self._clear_model_preview('battery')
                if not enabled:
                    self._clear_model_preview('outputs_disabled')
                    dark_hours = load_settings().dark_hours.is_active()
                    for candidate in self.runtime.devices:
                        try:
                            program = "off" if dark_hours else program_for_agent_mode(
                                AgentMode.IDLE_READY, led_count=led_count_for_target(candidate.target),
                            )
                            write_led_program(program, device_path=candidate.target)
                            self.output_errors.pop(candidate.device_id or str(candidate.root.expanduser()), None)
                        except Exception as exc:
                            self.output_errors[candidate.device_id or str(candidate.root)] = str(exc)
                    self.last_program_by_target.clear()
                return {'ok': True, 'output_errors': dict(self.output_errors)}
            if kind == 'play_lid_animation':
                self.play_lid_animation(command.get('kind'), program=command.get('program'),
                    duration=command.get('duration_seconds'))
                return {'ok': True}
            if kind == 'write_led':
                hold = duration('hold_seconds', 1.5)
                program, target = command.get('program'), command.get('target')
                if not isinstance(program, str) or not isinstance(target, str) or not target:
                    raise StatusError('Invalid LED write command')
                if program.strip() != "off" and load_settings().dark_hours.is_active():
                    raise StatusError('Device previews are paused during Dark Hours')
                self._clear_model_preview('stopped')
                result = write_led_program(program, device_path=Path(target))
                self.manual_pause_until = time.monotonic() + hold
                # Automatic mode must restore even if it matches an older write.
                self.last_program_by_target.pop(f'file:{target}', None)
                self.last_program_by_target.pop(f'file:{result}', None)
                for candidate in self.runtime.devices:
                    if candidate.target == result:
                        self.output_errors.pop(candidate.device_id or str(candidate.root.expanduser()), None)
                return {'ok': True, 'target': str(result)}
            if kind == 'start_model_preview':
                preview_seconds = duration('duration_seconds', DEFAULT_MODEL_PREVIEW_SECONDS)
                if preview_seconds <= 0 or preview_seconds > MAX_MODEL_PREVIEW_SECONDS:
                    raise StatusError('Invalid preview duration')
                raw_program_8 = command.get('program_8')
                raw_program_2 = command.get('program_2')
                if not isinstance(raw_program_8, str) or not isinstance(raw_program_2, str):
                    raise StatusError('Invalid model preview program')
                try:
                    program_8 = normalize_led_text(raw_program_8)
                    program_2 = normalize_led_text(raw_program_2)
                    validate_led_text(program_8)
                    validate_led_text(program_2)
                    validate_led_text(apply_brightness(program_8, 128))
                    validate_led_text(apply_brightness(program_2, 128))
                except DeviceWriteError as exc:
                    raise StatusError(str(exc)) from exc
                raw_label = command.get('label', '')
                label = raw_label.strip()[:120] if isinstance(raw_label, str) else ''
                now = time.monotonic()
                settings = load_settings()
                if not self.outputs_enabled:
                    raise StatusError('Connect LEDs before previewing.')
                if now < self.ui_pause_until:
                    raise StatusError('LED output is temporarily paused.')
                if settings.dark_hours.is_active():
                    raise StatusError('Device previews are paused during Dark Hours.')
                if now < self.animation_until or (
                    self.runtime.lid_closed_led_hold_active
                    and self.runtime.should_hold_lid_closed_led_state()
                ):
                    raise StatusError('Preview is unavailable during a lid animation.')
                if now < self.battery_preview_until:
                    raise StatusError('Preview is unavailable during a battery preview.')
                if self._battery_display_blocks_preview(settings):
                    raise StatusError('Preview is unavailable while LEDs are set to Battery display.')
                snapshot = self.monitor.snapshot(include_stale=False)
                if snapshot.aggregate.mode in {
                    AgentMode.WAITING_FOR_INPUT,
                    AgentMode.BLOCKED_ERROR,
                }:
                    raise StatusError('Preview unavailable while an agent needs attention.')
                self.manual_pause_until = 0.0
                self.model_preview_id += 1
                self.model_preview_program_8 = program_8
                self.model_preview_program_2 = program_2
                self.model_preview_until = now + preview_seconds
                self.model_preview_label = label
                self.model_preview_end_reason = ''
                self._sync_outputs()
                return {
                    'ok': True,
                    'model_preview': self.model_preview_status(now=now),
                    'output_errors': dict(self.output_errors),
                }
            if kind == 'stop_model_preview':
                raw_reason = command.get('reason', 'stopped')
                reason = raw_reason if raw_reason in {'stopped', 'closed', 'finished'} else 'stopped'
                was_active = self._clear_model_preview(reason)
                self._sync_outputs()
                return {
                    'ok': True,
                    'stopped': was_active,
                    'model_preview': self.model_preview_status(),
                    'output_errors': dict(self.output_errors),
                }
            raise StatusError('Unsupported daemon command')


def run_service() -> int:
    return SidePulseService().run()
