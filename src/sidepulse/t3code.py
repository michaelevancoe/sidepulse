"""Read recent T3 Code provider events and report status through the SidePulse daemon."""
from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterator, Mapping

from .model_colors import clean_model_identifier, extract_model_from_payload
from .models import provider_label
from .origin import t3_data_dir, t3_environment_id, t3_link_for_thread
from .program_adapter import clean_text, provider_report, question_text
from .program_status import MAX_SESSIONS, SESSION_CLOSED_EVENT, T3_TITLE_SOURCE, StatusError, hook_scope

MAX_FILE_AGE = 24 * 60 * 60
MAX_FILES = 16
MAX_TAIL_BYTES = 1024 * 1024
REPLAY_ERROR_GRACE_MS = 60_000
LOG_NAME = re.compile(r"events\.(.+)\.log(?:\.\d+)?")
PROVIDER_NAME = re.compile(r"[a-zA-Z0-9_.+-]{1,32}")
TOOL_TYPES = ("command", "tool", "file_change", "web_search", "image_view")
FAILED_STATES = {"failed", "error", "errored"}
INTERRUPTED_STATES = frozenset({
    "interrupted",
    "cancelled",
    "canceled",
    "aborted",
    "stopped",
})
INTERRUPT_SIGNAL_TOKENS = frozenset({
    "interrupt",
    "interrupted",
    "interrupt_error",
    "interrupted_error",
    "fiber_interrupt",
    "interrupted_exception",
    "turn_interrupted",
    "user_interrupted",
    "abort",
    "aborted",
    "abort_error",
    "aborted_error",
    "request_aborted",
    "turn_aborted",
    "user_aborted",
    "cancel",
    "canceled",
    "cancelled",
    "cancel_error",
    "canceled_error",
    "cancelled_error",
    "request_canceled",
    "request_cancelled",
    "turn_canceled",
    "turn_cancelled",
    "user_canceled",
    "user_cancelled",
    "stopped",
    "turn_stopped",
    "user_stopped",
    "stopped_by_user",
    "empty",
    "client_closed",
    "session_closed",
    "aborted_by_user",
    "cancelled_by_user",
    "canceled_by_user",
    "system_aborted",
    "system_cancelled",
    "system_canceled",
    "interrupted_by_user",
    "interrupted_by_agent",
    "stopped_by_agent",
})
ACP_REQUEST_CANCELLED_CODE = -32800
REQUESTS = {"request.opened": "permission", "user-input.requested": "question"}
RESOLUTIONS = {"request.resolved": "permission", "user-input.resolved": "question"}
TERMINAL_STATES = {"done", "idle", "error", "clear"}
TOOL_COMPLETIONS = {"item.completed", "task.completed"}


def string(value: object) -> str | None:
    if isinstance(value, str) and value and len(value) <= 512:
        if all(32 <= ord(char) < 127 or ord(char) >= 160 for char in value):
            try:
                if len(value.encode()) <= 512:
                    return value
            except UnicodeError:
                pass
    return None


def object_dict(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def _normalize_token(value: object) -> str:
    raw = string(value)
    if not raw:
        return ""
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", raw.strip())
    text = re.sub(r"[^a-zA-Z0-9]+", "_", text)
    return text.strip("_").lower()


def _is_interrupt_token(value: object) -> bool:
    return _normalize_token(value) in INTERRUPT_SIGNAL_TOKENS


def _payload_indicates_interrupt(payload: dict) -> bool:
    for key in ("errorTag", "stopReason", "stop_reason", "reason", "terminationReason", "termination_reason"):
        if _is_interrupt_token(payload.get(key)):
            return True
    for key in ("errorCode", "code"):
        if payload.get(key) in {ACP_REQUEST_CANCELLED_CODE, str(ACP_REQUEST_CANCELLED_CODE)}:
            return True
    result = object_dict(payload.get("result"))
    for key in ("stopReason", "stop_reason", "reason", "terminationReason", "termination_reason"):
        if _is_interrupt_token(result.get(key)):
            return True
    error = object_dict(payload.get("error"))
    if error:
        if error.get("code") in {ACP_REQUEST_CANCELLED_CODE, str(ACP_REQUEST_CANCELLED_CODE)}:
            return True
        for key in ("tag", "errorTag", "name", "type", "reason", "stopReason", "terminationReason"):
            if _is_interrupt_token(error.get(key)):
                return True
    return False


def _payload_indicates_error(payload: dict) -> bool:
    if _payload_indicates_interrupt(payload):
        return False
    for key in ("errorTag", "reason", "stopReason", "stop_reason", "terminationReason", "termination_reason"):
        if _normalize_token(payload.get(key)):
            return True
    for key in ("errorCode", "code"):
        val = payload.get(key)
        if val is not None and val != "" and val not in {ACP_REQUEST_CANCELLED_CODE, str(ACP_REQUEST_CANCELLED_CODE)}:
            return True
    err = payload.get("error")
    if isinstance(err, dict):
        return bool(err)
    if string(err):
        return True
    return False


@dataclass(frozen=True)
class ProviderEvent:
    provider: str
    thread: str
    date: int
    event: str
    native_id: str | None
    cwd: str | None
    kind: str | None
    state: str | None
    tool: str | None
    request_id: str | None
    native: bool = False
    title: str | None = None
    message_question: bool = False
    question: str | None = None
    acp_request: bool = False
    model: str | None = None
    explicit_interrupt: bool = False
    from_startup_file: bool = False

    @property
    def ends_wait(self) -> bool:
        return self.event == "turn.started" or (
            self.state in TERMINAL_STATES and self.event not in TOOL_COMPLETIONS
        )


def _normalize_provider(value: object) -> str | None:
    provider = string(value)
    if not provider or not PROVIDER_NAME.fullmatch(provider):
        return None
    return {"claudeAgent": "claude", "openCode": "opencode"}.get(provider, provider.lower())


def _parse_iso_ms(value: object) -> int | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if timestamp.tzinfo is None:
            return None
        return int(timestamp.timestamp() * 1000)
    except (ValueError, OverflowError, OSError):
        return None


def parse_event(line: bytes, thread_from_file: str | None = None) -> ProviderEvent | None:
    prefix, marker, entry = line.partition(b"] ")
    stream, separator, body = entry.partition(b": ")
    if not marker or not separator or stream not in {b"CANON", b"NTIVE"} or not prefix.startswith(b"["):
        return None
    try:
        event = json.loads(body)
        if not isinstance(event, dict):
            return None
        date = event.get("createdAt") or prefix[1:].decode()
        date_ms = _parse_iso_ms(date)
        if date_ms is None:
            return None
    except (ValueError, AttributeError, OverflowError, RecursionError):
        return None
    if stream == b"NTIVE":
        return parse_native_event(event, thread_from_file, date_ms)
    provider = _normalize_provider(event.get("provider"))
    thread, name = map(string, (event.get("threadId"), event.get("type")))
    if not provider or not thread or not name:
        return None
    payload = object_dict(event.get("payload"))
    raw = object_dict(object_dict(event.get("raw")).get("payload"))
    native_id = next((value for data in (payload, raw, object_dict(payload.get("detail")))
                      for key in ("providerThreadId", "session_id", "sessionId", "conversation_id",
                                  "conversationId", "threadId")
                      if (value := string(data.get(key))) and value != thread), None)
    config = object_dict(payload.get("config"))
    cwd = clean_cwd(config.get("cwd")) if name in {"session.configured", "thread.configured"} else None
    model = extract_model_from_payload(payload) or extract_model_from_payload(raw)
    tool_type = (string(payload.get("itemType")) or "").lower()
    tool = None
    if name in {"item.started", "task.started"} and (
        name == "task.started" or any(word in tool_type for word in TOOL_TYPES)
    ):
        data = object_dict(payload.get("data"))
        # Only use labels. Command text and output may contain private data.
        tool = string(data.get("toolName")) or string(data.get("tool_name")) or string(payload.get("title"))
        tool = tool or tool_type or "Tool"
    state = event_state(name, payload)
    if state == "idle" and name in {"turn.completed", "turn.aborted", "turn.cancelled", "turn.canceled"}:
        name = "turn.interrupted"
    kind = REQUESTS.get(name) or RESOLUTIONS.get(name)
    if kind and payload.get("kind") == "user-input":
        kind = "question"
    request_id = request_key(event.get("requestId")) or request_key(payload.get("requestId"))
    if state or native_id or cwd or tool or model:
        return ProviderEvent(
            provider, thread, date_ms, name, native_id, cwd, kind, state, tool, request_id,
            message_question=bool(request_id and name == "user-input.requested"
                                  and payload.get("responseMode") == "message"),
            question=question_text(payload) if name == "user-input.requested" else None,
            model=model,
        )
    return None


def clean_cwd(value: object) -> str | None:
    return value if isinstance(value, str) and value == clean_text(value, 4096) else None


def request_key(value: object) -> str | None:
    if type(value) is int and abs(value) <= 9007199254740991:
        return str(value)
    return string(value)


CODEX_REQUESTS = {
    "item/commandExecution/requestApproval": ("request.opened", "permission"),
    "item/fileChange/requestApproval": ("request.opened", "permission"),
    "item/permissions/requestApproval": ("request.opened", "permission"),
    "item/tool/requestUserInput": ("user-input.requested", "question"),
    "mcpServer/elicitation/request": ("user-input.requested", "question"),
}
CODEX_TOOL_LABELS = {
    "commandExecution": "Shell command",
    "fileChange": "File change",
    "mcpToolCall": "MCP tool",
    "dynamicToolCall": "Tool call",
    "webSearch": "Web search",
    "imageView": "Image view",
}


def acp_request_event(frame: dict, thread: str | None, date: int) -> ProviderEvent | None:
    provider = _normalize_provider(frame.get("provider"))
    thread_id = string(frame.get("threadId"))
    if not provider or not thread_id or thread_id == "_global":
        return None
    payload = object_dict(frame.get("payload"))
    method = string(payload.get("method"))
    status = (string(payload.get("status")) or "").lower()
    model = extract_model_from_payload(payload)
    event_date = _parse_iso_ms(frame.get("createdAt")) or date
    name, state = None, None
    explicit_interrupt = False
    if method == "session/prompt":
        if status == "started":
            name, state = "turn.started", "working"
        elif status == "succeeded":
            if _payload_indicates_interrupt(payload):
                name, state, explicit_interrupt = "turn.interrupted", "idle", True
            else:
                name, state = "turn.completed", "done"
        elif status in INTERRUPTED_STATES:
            name, state, explicit_interrupt = "turn.interrupted", "idle", True
        elif status == "failed":
            if _payload_indicates_interrupt(payload):
                name, state, explicit_interrupt = "turn.interrupted", "idle", True
            elif _payload_indicates_error(payload):
                name, state = "turn.aborted", "error"
            else:
                name, state, explicit_interrupt = "turn.interrupted", "idle", False
    elif method == "session/cancel" and status in {"started", "succeeded", ""}:
        return ProviderEvent(
            provider, thread_id, event_date, "turn.cancel_requested", None, None, None, None, None, None,
            native=True, acp_request=True, model=model,
        )
    elif method == "session/close" and status == "succeeded":
        name, state = "session.exited", "clear"
    elif method in {"initialize", "session/new", "session/load", "session/resume"} and status == "started":
        return ProviderEvent(
            provider, thread_id, event_date, "session.started", None, None, None, None, None, None,
            native=True, acp_request=True, model=model,
        )
    if not name or not state:
        if model is not None:
            return ProviderEvent(
                provider, thread_id, event_date, method or "session.model", None, None, None, None, None, None,
                native=True, acp_request=True, model=model,
            )
        return None
    return ProviderEvent(
        provider, thread_id, event_date, name, None, None, None, state, None, None,
        native=True, acp_request=True, model=model, explicit_interrupt=explicit_interrupt,
    )


def parse_native_event(event: dict, thread: str | None, date: int) -> ProviderEvent | None:
    frame = object_dict(event.get("event"))
    if not event.get("protocol") and frame.get("kind") == "request":
        return acp_request_event(frame, thread, date)
    if not string(thread) or thread == "_global" or event.get("kind") != "protocol":
        return None
    if frame.get("stage") != "decoded":
        return None
    protocol = event.get("protocol")
    payload = object_dict(frame.get("payload"))
    direction = frame.get("direction")
    if protocol == "codex.app-server" and event.get("provider") == "codex":
        return codex_native_event(payload, direction, thread, date)
    if protocol == "claude-agent-sdk.query" and event.get("provider") == "claudeAgent":
        return claude_native_event(payload, direction, thread, date)
    return None


def codex_native_event(packet: dict, direction: object, thread: str, date: int) -> ProviderEvent | None:
    method = string(packet.get("method"))
    params = object_dict(packet.get("params"))
    native_thread = object_dict(params.get("thread"))
    native_id = string(params.get("threadId")) or string(native_thread.get("id"))
    cwd = clean_cwd(native_thread.get("cwd")) or clean_cwd(params.get("cwd"))
    title = string(native_thread.get("name"))
    model = (
        clean_model_identifier(params.get("model"))
        or clean_model_identifier(native_thread.get("model"))
        or clean_model_identifier(object_dict(params.get("turn")).get("model"))
    )
    if method == "thread/name/updated":
        title = string(params.get("threadName"))
    name, state, kind, tool, wait = "thread.configured", None, None, None, None
    question = None
    if direction == "outgoing":
        if method == "turn/start":
            name, state = "turn.started", "working"
        elif method is None and ("result" in packet or "error" in packet):
            name, state, wait = "request.resolved", "working", request_key(packet.get("id"))
            if wait is None:
                return None
        elif method not in {"thread/start", "thread/resume"}:
            return None
    elif direction == "incoming":
        if method in CODEX_REQUESTS:
            name, kind = CODEX_REQUESTS[method]
            state, wait = "blocked", request_key(packet.get("id"))
            if kind == "question":
                question = question_text(params)
        elif method == "serverRequest/resolved":
            name, state, wait = "request.resolved", "working", request_key(params.get("requestId"))
        elif method == "turn/started":
            name, state = "turn.started", "working"
        elif method == "turn/completed":
            turn = object_dict(params.get("turn"))
            name = "turn.completed"
            state = event_state(name, {"state": turn.get("status"), "reason": turn.get("reason")})
            if state == "idle":
                name = "turn.interrupted"
        elif method == "thread/status/changed":
            name = "thread.state.changed"
            state = event_state(name, {"state": object_dict(params.get("status")).get("type")})
        elif method in {"item/started", "item/completed"}:
            item = object_dict(params.get("item"))
            label = CODEX_TOOL_LABELS.get(string(item.get("type")))
            if label is None:
                return None
            name = "item.started" if method == "item/started" else "item.completed"
            tool = label if name == "item.started" else None
            state = event_state(name, item)
        elif method in {"error", "thread/realtime/error"} and not params.get("willRetry"):
            name, state = "runtime.error", "error"
        elif method != "thread/started" and native_id is None:
            return None
    if state or native_id or cwd or title or model:
        return ProviderEvent("codex", thread, date, name, native_id, cwd, kind, state, tool, wait,
                             native=True, title=title, question=question, model=model)
    return None


def claude_native_event(packet: dict, direction: object, thread: str, date: int) -> ProviderEvent | None:
    message_type = packet.get("type")
    native_id = string(packet.get("session_id"))
    cwd = None
    title = None
    model = None
    name, state, tool, kind, request_id = "thread.configured", None, None, None, None
    question = None
    if direction == "outgoing" and message_type == "query.open":
        options = object_dict(packet.get("options"))
        cwd = clean_cwd(options.get("cwd"))
        model = clean_model_identifier(options.get("model"))
    elif direction == "outgoing" and message_type == "prompt.offer":
        name, state = "turn.started", "working"
    elif direction == "incoming" and message_type == "system":
        subtype = packet.get("subtype")
        if subtype == "init":
            cwd = clean_cwd(packet.get("cwd"))
            model = clean_model_identifier(packet.get("model"))
        elif subtype == "session_title_changed":
            title = string(packet.get("title"))
    elif direction == "incoming" and message_type == "assistant":
        message = object_dict(packet.get("message"))
        model = clean_model_identifier(message.get("model"))
        content = message.get("content")
        for block in content if isinstance(content, list) else ():
            block = object_dict(block)
            if block.get("type") == "tool_use":
                tool = string(block.get("name")) or "Tool"
                name, state = "item.started", "working"
                if tool == "AskUserQuestion":
                    name, state, kind = "user-input.requested", "blocked", "question"
                    request_id = string(block.get("id"))
                    question = question_text(block.get("input"))
                break
    elif direction == "incoming" and message_type == "user" and "tool_use_result" in packet:
        content = object_dict(packet.get("message")).get("content")
        for block in content if isinstance(content, list) else ():
            block = object_dict(block)
            if block.get("type") == "tool_result":
                request_id = string(block.get("tool_use_id"))
                break
        name, state = "item.completed", "working"
    elif direction == "incoming" and message_type == "result":
        if _is_interrupt_token(packet.get("subtype")) or _payload_indicates_interrupt(packet):
            name, state = "turn.interrupted", "idle"
        else:
            name = "turn.completed"
            state = "error" if packet.get("is_error") is True else "done"
    if state or native_id or cwd or title or model:
        return ProviderEvent("claude", thread, date, name, native_id, cwd, kind, state, tool, request_id,
                             native=True, title=title, question=question, model=model)
    return None


def event_state(name: str, payload: dict) -> str | None:
    state = (string(payload.get("state")) or "").lower()
    if name in {"turn.interrupted", "turn.cancelled", "turn.canceled"}:
        return "idle"
    if name == "turn.aborted":
        if _payload_indicates_interrupt(payload) or state in INTERRUPTED_STATES:
            return "idle"
        return "error" if state in FAILED_STATES else "idle"
    if name == "turn.completed":
        if _payload_indicates_interrupt(payload) or state in INTERRUPTED_STATES:
            return "idle"
        return "error" if state in FAILED_STATES else "done"
    if name == "session.exited":
        return "clear"
    if name in {"runtime.error", "thread.realtime.error"}:
        return "error"
    if name in REQUESTS:
        return "blocked"
    if name in RESOLUTIONS or name in {"turn.started", "task.started", "item.started"}:
        return "working"
    if name in TOOL_COMPLETIONS:
        status = (string(payload.get("status")) or "").lower()
        return "error" if status in FAILED_STATES else "working"
    if name in {"thread.state.changed", "session.state.changed"}:
        if state in {"idle", "ready"}:
            return "done" if state == "idle" else "idle"
        if state in INTERRUPTED_STATES:
            return "idle"
        if state in FAILED_STATES:
            return "error"
        if state in {"busy", "running", "active"}:
            return "working"
        if state in {"closed", "exited"}:
            return "clear"
    return None


@dataclass
class ThreadStatus:
    event: ProviderEvent | None = None
    session_id: str | None = None
    cwd: str | None = None
    title: str | None = None
    model: str | None = None
    pending: dict[str, str] = field(default_factory=dict)
    message_questions: dict[str, int] = field(default_factory=dict)
    question_messages: dict[str, str] = field(default_factory=dict)
    wait_cleared_at: int = 0
    active_prompts: int = 0
    burst_started_at: int = 0
    previous_burst_started_at: int = 0
    last_prompt_started_at: int = 0
    last_inner_completed_at: int = 0
    cancel_requested: bool = False

    def apply(self, event: ProviderEvent) -> None:
        self.session_id = event.native_id or self.session_id
        self.cwd = event.cwd or self.cwd
        self.title = event.title or self.title
        self.model = event.model or self.model
        if event.acp_request and event.event == "session.started":
            self.active_prompts = 0
            self.last_inner_completed_at = 0
            self.cancel_requested = False
            return
        if event.acp_request and event.event == "turn.cancel_requested":
            if self.active_prompts > 0:
                self.cancel_requested = True
            return
        if event.state is None:
            return
        if event.acp_request:
            if event.event == "turn.started":
                if self.active_prompts == 0:
                    if self.burst_started_at:
                        self.previous_burst_started_at = self.burst_started_at
                    self.burst_started_at = event.date
                    self.last_inner_completed_at = 0
                self.active_prompts += 1
                self.last_prompt_started_at = event.date
                self.cancel_requested = False
            elif event.event in {"turn.completed", "turn.interrupted", "turn.aborted"}:
                if self.active_prompts > 0:
                    self.active_prompts -= 1
                if self.active_prompts > 0:
                    self.last_inner_completed_at = event.date
                    return
                if self.cancel_requested and event.event in {"turn.completed", "turn.aborted", "turn.interrupted"}:
                    event = replace(event, event="turn.interrupted", state="idle", explicit_interrupt=True)
                self.cancel_requested = False
            elif event.event == "session.exited":
                self.active_prompts = 0
                self.burst_started_at = 0
                self.previous_burst_started_at = 0
                self.last_prompt_started_at = 0
                self.last_inner_completed_at = 0
                self.cancel_requested = False
        if event.ends_wait:
            for request_id in self.pending:
                self.question_messages.pop(request_id, None)
            self.pending.clear()
            self.wait_cleared_at = event.date
        if event.message_question:
            # T3 accepts this answer as a later message. Ending the turn leaves it open.
            self.message_questions[event.request_id] = event.date
        elif event.event in REQUESTS:
            self.pending[event.request_id or event.kind] = event.kind
        elif event.event in RESOLUTIONS:
            self.question_messages.pop(event.request_id or event.kind, None)
            if event.request_id in self.message_questions:
                self.resolve_message_question(event.request_id, event.date)
                return
            resolved = self.pending.pop(event.request_id or event.kind, None)
            if event.native and resolved is None:
                return
            if resolved is not None and not self.pending:
                self.wait_cleared_at = event.date
        elif event.provider == "claude" and event.native and event.event == "item.completed":
            self.question_messages.pop(event.request_id, None)
            resolved = self.pending.pop(event.request_id, None)
            if resolved is not None and not self.pending:
                self.wait_cleared_at = event.date
        if event.question:
            self.question_messages[event.request_id or event.kind] = event.question
        self.event = event

    def resolve_message_question(self, request_id: str, date: int, *, answered: bool = False) -> None:
        if date < self.message_questions[request_id]:
            return
        del self.message_questions[request_id]
        self.question_messages.pop(request_id, None)
        self.wait_cleared_at = max(self.wait_cleared_at, date)
        if self.event and date >= self.event.date:
            state = "working" if answered or self.event.message_question else self.event.state
            self.event = replace(self.event, date=date, event="user-input.resolved", state=state,
                                 message_question=False)

    def report(
        self,
        environment_id: str | None,
        thread_title: str | None = None,
        thread_model: str | None = None,
    ) -> dict:
        event = self.event
        state = "blocked" if self.pending or self.message_questions else event.state
        kind = next(iter(self.pending.values()), "question" if self.message_questions else None)
        scope = hook_scope(event.provider, self.session_id or event.thread)
        origin = f"{provider_label(event.provider)} in T3 Code"
        tool = event.tool if state == "working" else None
        event_name = event.event
        if state == "clear":
            event_name = SESSION_CLOSED_EVENT
        elif self.message_questions and not self.pending:
            event_name = "user-input.requested"
        context = {"session_id": self.session_id, "cwd": self.cwd,
                   "origin": origin, "display_name": origin,
                   "event_name": event_name, "tool_name": tool,
                   "mode": "tool_running" if tool else None, "t3_link": t3_link_for_thread(environment_id, event.thread),
                   "title": thread_title or self.title,
                   "title_source": T3_TITLE_SOURCE if thread_title else "session" if self.title else None,
                   "model": thread_model or self.model}
        status = {"state": state}
        if kind:
            status["kind"] = kind
        if state == "blocked":
            request_id = next(iter(self.pending), next(iter(self.message_questions), None))
            if message := self.question_messages.get(request_id):
                status["msg"] = message
        return provider_report(event.provider, scope, status, context)


def read_events(path: Path) -> Iterator[ProviderEvent]:
    match = LOG_NAME.fullmatch(path.name)
    thread = match[1] if match else None
    with path.open("rb") as handle:
        end = handle.seek(0, os.SEEK_END)
        start = max(0, end - MAX_TAIL_BYTES)
        handle.seek(start)
        data = handle.read(end - start)
    lines = data.split(b"\n")
    # The first line may be truncated, and a writer may still be appending the last.
    for line in lines[bool(start):-1]:
        event = parse_event(line, thread)
        if event:
            yield event


def log_directory(base: Path) -> Path:
    return base / "userdata" / "logs" / "provider"


def monitoring_status(
    base: Path | None = None, *, enabled: bool = True, files_read: int | None = None,
) -> dict:
    base = t3_data_dir(os.environ) if base is None else base
    root = log_directory(base)
    return {
        "enabled": enabled,
        "log_directory": str(root),
        "log_directory_exists": files_read is not None and root.is_dir(),
        "files_read": files_read,
        "thread_links_available": files_read is not None and bool(
            t3_environment_id({"T3CODE_HOME": str(base)})
        ),
    }


def monitoring_status_label(status: dict) -> str:
    if not status.get("enabled", True):
        return "Disabled"
    files_read = status.get("files_read")
    if files_read is None:
        return "Enabled · Waiting for scanner"
    if not status.get("log_directory_exists"):
        return "Enabled · Waiting for provider logs"
    if not files_read:
        return "Enabled · Waiting for recent events"
    return "Enabled · Reading provider logs"


def database_signature(database: Path) -> tuple[int | None, int | None]:
    versions = []
    for path in (database, database.with_name(f"{database.name}-wal")):
        try:
            versions.append(path.stat().st_mtime_ns)
        except OSError:
            versions.append(None)
    return tuple(versions)


def read_message_question_resolutions(database: Path, threads: list[ThreadStatus], now_ms: int) -> None:
    if not threads:
        return
    try:
        with closing(sqlite3.connect(database.absolute().as_uri() + "?mode=ro", uri=True, timeout=0.1)) as connection:
            for status in threads:
                for request_id in tuple(status.message_questions):
                    # T3 records message replies and dismissals in its activity projection.
                    # Read only the activity ID and timestamp.
                    answer_id = f"async-answer:{request_id}"
                    rows = connection.execute(
                        """SELECT activity_id, created_at FROM projection_thread_activities
                           WHERE activity_id IN (?, ?) AND thread_id = ? AND kind = 'user-input.resolved'""",
                        (answer_id, f"async-dismiss:{request_id}", status.event.thread),
                    )
                    for activity_id, value in rows:
                        if not isinstance(value, str):
                            continue
                        try:
                            timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
                            date = int(timestamp.timestamp() * 1000) if timestamp.tzinfo else 0
                        except (ValueError, OverflowError, OSError):
                            continue
                        if status.message_questions[request_id] <= date <= now_ms:
                            status.resolve_message_question(request_id, date, answered=activity_id == answer_id)
                            break
    except sqlite3.Error:
        return


def read_thread_titles(userdata: Path, thread_ids: set[str]) -> dict[str, str]:
    titles: dict[str, str] = {}
    for filename, table in (
        ("statev2.sqlite", "orchestration_v2_projection_threads"),
        ("state.sqlite", "projection_threads"),
    ):
        missing = thread_ids - titles.keys()
        if not missing:
            break
        path = userdata / filename
        placeholders = ", ".join("?" for _ in missing)
        try:
            with closing(sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True, timeout=0.1)) as db:
                rows = db.execute(f"SELECT thread_id, title FROM {table} WHERE thread_id IN ({placeholders})",
                                  tuple(missing))
                for thread_id, value in rows:
                    if isinstance(value, str) and (title := clean_text(value.strip(), 512)):
                        titles[thread_id] = title
        except sqlite3.Error:
            continue
    return titles


def _table_columns(db: sqlite3.Connection, table: str) -> set[str]:
    rows = db.execute(f"PRAGMA table_info({table})").fetchall()
    return {row[1] for row in rows if len(row) > 1 and isinstance(row[1], str)}


def _parse_closed_thread_state(
    *,
    archived_col: object = None,
    deleted_col: object = None,
    settled_col: object = None,
    settled_override_col: object = None,
    unsettled_col: object = None,
    payload_json: object = None,
) -> tuple[str, int] | None:
    payload: dict = {}
    if isinstance(payload_json, str) and payload_json.strip():
        try:
            parsed = json.loads(payload_json)
            if isinstance(parsed, dict):
                payload = parsed
        except ValueError:
            pass
    archived_val = string(archived_col) or string(payload.get("archivedAt"))
    deleted_val = string(deleted_col) or string(payload.get("deletedAt"))
    if archived_val or deleted_val:
        times = [t for t in (_parse_iso_ms(archived_val), _parse_iso_ms(deleted_val)) if t is not None]
        return ("archived", max(times) if times else 0)

    settled_val = string(settled_col) or string(payload.get("settledAt"))
    unsettled_val = string(unsettled_col) or string(payload.get("unsettledAt"))
    override_val = string(settled_override_col) or string(payload.get("settledOverride"))
    override_norm = override_val.strip().lower() if override_val else ""
    settled_ms = _parse_iso_ms(settled_val)
    unsettled_ms = _parse_iso_ms(unsettled_val)
    if (
        (override_norm == "settled" or bool(settled_val))
        and override_norm != "unsettled"
        and (unsettled_ms is None or (settled_ms is not None and settled_ms >= unsettled_ms))
    ):
        return ("settled", settled_ms or 0)
    return None


def read_thread_closed_at(userdata: Path, thread_ids: set[str]) -> dict[str, tuple[str, int]] | None:
    """Return closed status ('archived' or 'settled') and timestamp ms for finished T3 threads."""
    if not thread_ids:
        return {}
    closed: dict[str, tuple[str, int]] = {}
    checked: set[str] = set()
    candidates = ("archived_at", "deleted_at", "settled_at", "settled_override", "unsettled_at", "payload_json")
    for filename, table in (
        ("statev2.sqlite", "orchestration_v2_projection_threads"),
        ("statev2.sqlite", "projection_threads"),
        ("state.sqlite", "projection_threads"),
    ):
        missing = sorted(thread_ids - checked)
        if not missing:
            break
        db_path = userdata / filename
        if not db_path.exists():
            continue
        try:
            with closing(sqlite3.connect(db_path.absolute().as_uri() + "?mode=ro", uri=True, timeout=0.1)) as db:
                columns = _table_columns(db, table)
                if "thread_id" not in columns:
                    continue
                selected = [col for col in candidates if col in columns]
                if not selected:
                    continue
                select_sql = ", ".join(["thread_id", *selected])
                for start in range(0, len(missing), 500):
                    batch = missing[start:start + 500]
                    placeholders = ", ".join("?" for _ in batch)
                    rows = db.execute(
                        f"SELECT {select_sql} FROM {table} WHERE thread_id IN ({placeholders})",
                        tuple(batch),
                    )
                    for row in rows:
                        thread = string(row[0])
                        if not thread:
                            continue
                        checked.add(thread)
                        values = dict(zip(selected, row[1:]))
                        state = _parse_closed_thread_state(
                            archived_col=values.get("archived_at"),
                            deleted_col=values.get("deleted_at"),
                            settled_col=values.get("settled_at"),
                            settled_override_col=values.get("settled_override"),
                            unsettled_col=values.get("unsettled_at"),
                            payload_json=values.get("payload_json"),
                        )
                        if state is not None:
                            closed[thread] = state
        except sqlite3.Error as exc:
            message = str(exc).lower()
            if "no such table" in message or "no such column" in message:
                continue
            return None
    return closed


def _model_from_selection_json(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = json.loads(value)
    except ValueError:
        return None
    return extract_model_from_payload(parsed)


def read_thread_models(userdata: Path, thread_ids: set[str]) -> dict[str, str]:
    """Read active or configured model identifiers for T3 Code threads."""
    models: dict[str, str] = {}
    if not thread_ids:
        return models
    thread_list = list(thread_ids)

    v2_path = userdata / "statev2.sqlite"
    if v2_path.exists():
        try:
            with closing(sqlite3.connect(v2_path.absolute().as_uri() + "?mode=ro", uri=True, timeout=0.1)) as db:
                # 1. Latest orchestration run's modelSelection per thread.
                run_orders: dict[str, int] = {}
                try:
                    for start in range(0, len(thread_list), 500):
                        batch = thread_list[start:start + 500]
                        placeholders = ", ".join("?" for _ in batch)
                        rows = db.execute(
                            f"""SELECT thread_id, ordinal, payload_json
                                FROM orchestration_v2_projection_runs
                                WHERE thread_id IN ({placeholders})""",
                            tuple(batch),
                        )
                        for thread_id, ordinal, payload_json in rows:
                            thread = string(thread_id)
                            if not thread:
                                continue
                            order = ordinal if isinstance(ordinal, int) else 0
                            model = _model_from_selection_json(payload_json)
                            if model and (thread not in models or order >= run_orders.get(thread, -1)):
                                models[thread] = model
                                run_orders[thread] = order
                except sqlite3.Error:
                    pass

                # 2. Thread-level payload_json.modelSelection fallback.
                missing = [thread for thread in thread_list if thread not in models]
                if missing:
                    try:
                        for start in range(0, len(missing), 500):
                            batch = missing[start:start + 500]
                            placeholders = ", ".join("?" for _ in batch)
                            rows = db.execute(
                                f"""SELECT thread_id, payload_json
                                    FROM orchestration_v2_projection_threads
                                    WHERE thread_id IN ({placeholders})""",
                                tuple(batch),
                            )
                            for thread_id, payload_json in rows:
                                thread = string(thread_id)
                                if not thread:
                                    continue
                                model = _model_from_selection_json(payload_json)
                                if model:
                                    models[thread] = model
                    except sqlite3.Error:
                        pass

                # 3. Provider session model column fallback.
                missing = [thread for thread in thread_list if thread not in models]
                if missing:
                    try:
                        for start in range(0, len(missing), 500):
                            batch = missing[start:start + 500]
                            placeholders = ", ".join("?" for _ in batch)
                            rows = db.execute(
                                f"""SELECT thread_id, model, updated_at
                                    FROM orchestration_v2_projection_provider_sessions
                                    WHERE thread_id IN ({placeholders}) AND model IS NOT NULL""",
                                tuple(batch),
                            )
                            latest_ms: dict[str, int] = {}
                            for thread_id, raw_model, updated_at in rows:
                                thread = string(thread_id)
                                model = clean_model_identifier(raw_model)
                                updated_ms = _parse_iso_ms(updated_at) or 0
                                if thread and model and updated_ms >= latest_ms.get(thread, -1):
                                    models[thread] = model
                                    latest_ms[thread] = updated_ms
                    except sqlite3.Error:
                        pass
        except sqlite3.Error:
            pass

    # 4. Legacy projection_threads.model_selection_json fallback.
    for filename in ("statev2.sqlite", "state.sqlite"):
        missing = [thread for thread in thread_list if thread not in models]
        if not missing:
            break
        db_path = userdata / filename
        if not db_path.exists():
            continue
        try:
            with closing(sqlite3.connect(db_path.absolute().as_uri() + "?mode=ro", uri=True, timeout=0.1)) as db:
                for start in range(0, len(missing), 500):
                    batch = missing[start:start + 500]
                    placeholders = ", ".join("?" for _ in batch)
                    rows = db.execute(
                        f"SELECT thread_id, model_selection_json FROM projection_threads WHERE thread_id IN ({placeholders})",
                        tuple(batch),
                    )
                    for thread_id, selection_json in rows:
                        thread = string(thread_id)
                        model = _model_from_selection_json(selection_json)
                        if thread and model:
                            models[thread] = model
        except sqlite3.Error:
            continue

    return models


@dataclass(frozen=True)
class V2TurnState:
    session_id: str | None = None
    status: str | None = None
    started_at: int | None = None
    completed_at: int | None = None


def _v2_matches_burst(status: ThreadStatus, v2: V2TurnState, *, terminal: bool) -> bool:
    if v2.completed_at is None or v2.completed_at < status.last_prompt_started_at:
        return False
    if status.previous_burst_started_at:
        if v2.started_at is None or v2.started_at <= status.previous_burst_started_at:
            return False
        if (
            v2.started_at < status.burst_started_at
            and abs(v2.started_at - status.burst_started_at)
            >= abs(v2.started_at - status.previous_burst_started_at)
        ):
            return False
    overlapped = status.burst_started_at < status.last_prompt_started_at
    if overlapped:
        starts_latest = (
            v2.started_at is not None
            and v2.started_at > status.burst_started_at
            and (
                v2.started_at >= status.last_prompt_started_at
                or abs(v2.started_at - status.last_prompt_started_at)
                < abs(v2.started_at - status.burst_started_at)
            )
        )
        if not terminal:
            return starts_latest
        if (
            not starts_latest
            and status.last_inner_completed_at
            and status.last_inner_completed_at < status.event.date
            and (
                v2.completed_at <= status.last_inner_completed_at
                or abs(v2.completed_at - status.event.date)
                >= abs(v2.completed_at - status.last_inner_completed_at)
            )
        ):
            return False
    return True


@dataclass
class _V2TurnRecord:
    pt_updated_ms: int
    session_id: str | None
    turn_rank: tuple[int, int, int]
    status: str | None
    started_at: int | None
    completed_at: int | None


def read_v2_provider_turns(userdata: Path, thread_ids: set[str]) -> dict[tuple[str, str], V2TurnState] | None:
    if not thread_ids:
        return {}
    path = userdata / "statev2.sqlite"
    if not path.exists():
        return {}
    thread_list = list(thread_ids)
    records: dict[tuple[str, str], _V2TurnRecord] = {}
    try:
        with closing(sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True, timeout=0.1)) as db:
            for start in range(0, len(thread_list), 500):
                batch = thread_list[start:start + 500]
                placeholders = ", ".join("?" for _ in batch)
                rows = db.execute(
                    f"""SELECT pt.thread_id, pt.provider, pt.updated_at, pt.payload_json,
                               t.ordinal, t.status, t.started_at, t.completed_at
                        FROM orchestration_v2_projection_provider_threads pt
                        LEFT JOIN orchestration_v2_projection_provider_turns t
                          ON t.provider_thread_id = pt.provider_thread_id
                        WHERE pt.thread_id IN ({placeholders})""",
                    tuple(batch),
                )
                for thread_id, raw_provider, pt_updated, payload_json, ordinal, turn_status, started_at, completed_at in rows:
                    provider = _normalize_provider(raw_provider)
                    thread = string(thread_id)
                    if not provider or not thread:
                        continue
                    native_id = None
                    if isinstance(payload_json, str):
                        try:
                            payload = json.loads(payload_json)
                            if isinstance(payload, dict):
                                native_id = string(object_dict(payload.get("nativeThreadRef")).get("nativeId"))
                        except ValueError:
                            pass
                    pt_updated_ms = _parse_iso_ms(pt_updated) or 0
                    started_ms = _parse_iso_ms(started_at)
                    completed_ms = _parse_iso_ms(completed_at)
                    turn_rank = (started_ms or 0, ordinal if isinstance(ordinal, int) else 0, completed_ms or 0)
                    turn_status_str = string(turn_status)

                    key = (provider, thread)
                    current = records.get(key)
                    if current is None:
                        records[key] = _V2TurnRecord(
                            pt_updated_ms=pt_updated_ms,
                            session_id=native_id,
                            turn_rank=turn_rank if turn_status_str else (-1, -1, -1),
                            status=turn_status_str,
                            started_at=started_ms,
                            completed_at=completed_ms,
                        )
                        continue
                    if native_id and (not current.session_id or pt_updated_ms >= current.pt_updated_ms):
                        current.pt_updated_ms = pt_updated_ms
                        current.session_id = native_id
                    if turn_status_str and turn_rank >= current.turn_rank:
                        current.turn_rank = turn_rank
                        current.status = turn_status_str
                        current.started_at = started_ms
                        current.completed_at = completed_ms
            failed_threads = sorted({
                thread for (_, thread), rec in records.items()
                if (rec.status or "").strip().lower() == "failed"
            })
            if failed_threads:
                try:
                    for start in range(0, len(failed_threads), 500):
                        batch = failed_threads[start:start + 500]
                        placeholders = ", ".join("?" for _ in batch)
                        run_rows = db.execute(
                            f"""SELECT pt.thread_id, pt.provider, t.ordinal, t.started_at, t.completed_at,
                                       a.status, r.status
                                FROM orchestration_v2_projection_provider_threads pt
                                JOIN orchestration_v2_projection_provider_turns t
                                  ON t.provider_thread_id = pt.provider_thread_id
                                LEFT JOIN orchestration_v2_projection_run_attempts a
                                  ON a.attempt_id = t.run_attempt_id
                                LEFT JOIN orchestration_v2_projection_runs r
                                  ON r.run_id = a.run_id
                                WHERE pt.thread_id IN ({placeholders})""",
                            tuple(batch),
                        )
                        for thread_id, raw_provider, ordinal, started_at, completed_at, attempt_status, run_status in run_rows:
                            provider = _normalize_provider(raw_provider)
                            thread = string(thread_id)
                            if not provider or not thread:
                                continue
                            current = records.get((provider, thread))
                            if current is None or (current.status or "").strip().lower() != "failed":
                                continue
                            started_ms = _parse_iso_ms(started_at)
                            completed_ms = _parse_iso_ms(completed_at)
                            turn_rank = (started_ms or 0, ordinal if isinstance(ordinal, int) else 0, completed_ms or 0)
                            if turn_rank != current.turn_rank:
                                continue
                            attempt_norm = (string(attempt_status) or "").strip().lower()
                            run_norm = (string(run_status) or "").strip().lower()
                            if attempt_norm in INTERRUPTED_STATES or run_norm in INTERRUPTED_STATES:
                                current.status = "interrupted"
                except sqlite3.Error as exc:
                    message = str(exc).lower()
                    if "no such table" not in message and "no such column" not in message:
                        raise

            remaining_failed = sorted({
                thread for (_, thread), rec in records.items()
                if (rec.status or "").strip().lower() == "failed"
            })
            if remaining_failed:
                try:
                    for start in range(0, len(remaining_failed), 500):
                        batch = remaining_failed[start:start + 500]
                        placeholders = ", ".join("?" for _ in batch)
                        item_rows = db.execute(
                            f"""SELECT pt.thread_id, pt.provider, t.ordinal, t.started_at, t.completed_at,
                                       ti.type, ti.status
                                FROM orchestration_v2_projection_provider_threads pt
                                JOIN orchestration_v2_projection_provider_turns t
                                  ON t.provider_thread_id = pt.provider_thread_id
                                LEFT JOIN orchestration_v2_projection_run_attempts a
                                  ON a.attempt_id = t.run_attempt_id
                                JOIN orchestration_v2_projection_turn_items ti
                                  ON (ti.provider_turn_id = t.provider_turn_id
                                      OR (a.run_id IS NOT NULL AND ti.run_id = a.run_id))
                                WHERE pt.thread_id IN ({placeholders})
                                  AND ti.type IN ('run_interrupt_result', 'run_interrupt_request', 'error')""",
                            tuple(batch),
                        )
                        for thread_id, raw_provider, ordinal, started_at, completed_at, item_type, item_status in item_rows:
                            provider = _normalize_provider(raw_provider)
                            thread = string(thread_id)
                            if not provider or not thread:
                                continue
                            current = records.get((provider, thread))
                            if current is None or (current.status or "").strip().lower() != "failed":
                                continue
                            started_ms = _parse_iso_ms(started_at)
                            completed_ms = _parse_iso_ms(completed_at)
                            turn_rank = (started_ms or 0, ordinal if isinstance(ordinal, int) else 0, completed_ms or 0)
                            if turn_rank != current.turn_rank:
                                continue
                            item_type_norm = (string(item_type) or "").strip().lower()
                            item_status_norm = (string(item_status) or "").strip().lower()
                            if item_type_norm in {"run_interrupt_result", "run_interrupt_request"} or (
                                item_type_norm == "error" and item_status_norm in INTERRUPTED_STATES
                            ):
                                current.status = "interrupted"
                except sqlite3.Error as exc:
                    message = str(exc).lower()
                    if "no such table" not in message and "no such column" not in message:
                        raise
    except sqlite3.Error as exc:
        message = str(exc).lower()
        if "no such table" in message or "no such column" in message:
            return {}
        return None
    return {
        key: V2TurnState(
            session_id=rec.session_id,
            status=rec.status,
            started_at=rec.started_at,
            completed_at=rec.completed_at,
        )
        for key, rec in records.items()
    }


class T3CodeSource:
    def __init__(
        self,
        submit: Callable[..., dict],
        *,
        env: Mapping[str, str] | None = None,
        started_at: float | None = None,
    ):
        self.submit = submit
        base = t3_data_dir(os.environ if env is None else env)
        self.root = log_directory(base)
        self.home = base
        self.files: dict[Path, tuple[tuple[int, int, int], list[ProviderEvent]]] = {}
        self.reported: dict[tuple[str, str], tuple[int, dict, int | None]] = {}
        self.environment_id: str | None = None
        self.userdata = self.home / "userdata"
        self.activity_database = self.userdata / "state.sqlite"
        self.metadata_signature: tuple[int | None, ...] | None = None
        self.retry = False
        self._started_at_explicit = started_at is not None
        init_now = time.time() if started_at is None else started_at
        self.started_at_ms = int(init_now * 1000)
        self._startup_inodes: set[int] = {sig[0] for sig in self.recent_files(init_now).values()}

    def diagnostics(self) -> dict:
        files = self.files.copy()
        return monitoring_status(
            self.home,
            files_read=sum(any(event.state for event in events) for _, events in files.values()),
        )

    def poll(self, *, now: float | None = None) -> None:
        now = time.time() if now is None else now
        cutoff_ms = int((now - MAX_FILE_AGE) * 1000)
        files = self.recent_files(now)
        unchanged = set(files) == set(self.files)
        for path, signature in files.items():
            if path in self.files and signature == self.files[path][0]:
                continue
            try:
                from_startup = signature[0] in self._startup_inodes
                records = [
                    replace(ev, from_startup_file=True) if from_startup else ev
                    for ev in read_events(path)
                ]
                self.files[path] = signature, records
                unchanged = False
            except OSError:
                continue
        self.files = {path: cached for path, cached in self.files.items() if path in files}

        for key, (date, report, _) in list(self.reported.items()):
            if date < cutoff_ms:
                try:
                    self.submit({**report, "status": {"state": "clear"}}, observed_at=date)
                except (OSError, StatusError):
                    continue
                del self.reported[key]
        if not self.files:
            return
        environment_id = t3_environment_id({"T3CODE_HOME": str(self.home)})
        metadata_signature = (
            *database_signature(self.activity_database),
            *database_signature(self.userdata / "statev2.sqlite"),
        )
        if (unchanged and not self.retry and self.environment_id == environment_id
                and self.metadata_signature == metadata_signature):
            return
        self.retry = False
        self.environment_id = environment_id
        self.metadata_signature = metadata_signature
        streams: dict[tuple[str, str, bool], ThreadStatus] = {}
        events = sorted((event for _, records in self.files.values() for event in records),
                        key=lambda event: event.date)
        now_ms = int(now * 1000)
        for event in events:
            if cutoff_ms <= event.date <= now_ms:
                streams.setdefault((event.provider, event.thread, event.native), ThreadStatus()).apply(event)
        questions = [status for status in streams.values() if status.message_questions]
        read_message_question_resolutions(self.activity_database, questions, now_ms)

        acp_thread_ids = {
            thread for (_, thread, native), status in streams.items()
            if native and status.event and status.event.acp_request
        }
        v2_turns = read_v2_provider_turns(self.userdata, acp_thread_ids)
        v2_unavailable = v2_turns is None
        if v2_unavailable:
            self.retry = True
            v2_turns = {}
        v2_outcomes = {
            "interrupted": ("turn.interrupted", "idle"),
            "cancelled": ("turn.interrupted", "idle"),
            "canceled": ("turn.interrupted", "idle"),
            "aborted": ("turn.interrupted", "idle"),
            "stopped": ("turn.interrupted", "idle"),
            "completed": ("turn.completed", "done"),
            "failed": ("turn.aborted", "error"),
        }
        for (provider, thread, native), status in streams.items():
            if not (native and status.event and status.event.acp_request):
                continue
            v2 = v2_turns.get((provider, thread))
            if v2 is None:
                continue
            if not status.session_id and v2.session_id:
                status.session_id = v2.session_id
            if status.event.event == "session.exited":
                continue
            v2_status = (v2.status or "").strip().lower()
            outcome = v2_outcomes.get(v2_status)
            if outcome and v2.completed_at is not None and cutoff_ms <= v2.completed_at <= now_ms:
                mapped_event, mapped_state = outcome
                if (
                    status.event.event in {"turn.completed", "turn.interrupted", "turn.aborted"}
                    and not (status.event.explicit_interrupt and mapped_state == "error")
                    and _v2_matches_burst(status, v2, terminal=True)
                    and (
                        status.last_prompt_started_at > 0
                        or v2.completed_at >= status.event.date
                        or abs(v2.completed_at - status.event.date) <= 5000
                    )
                    and (not v2.started_at or v2.started_at <= status.event.date)
                ):
                    status.event = replace(
                        status.event,
                        date=max(status.event.date, v2.completed_at),
                        event=mapped_event,
                        state=mapped_state,
                    )
                elif (
                    status.event.event == "turn.started"
                    and status.active_prompts <= 1
                    and v2.completed_at >= status.event.date
                    and _v2_matches_burst(status, v2, terminal=False)
                ):
                    status.event = replace(
                        status.event,
                        date=v2.completed_at,
                        event=mapped_event,
                        state=mapped_state,
                    )
            elif (
                v2_status == "running"
                and v2.started_at is not None
                and status.event.date < v2.started_at <= now_ms
                and status.event.event != "turn.started"
            ):
                status.event = replace(
                    status.event,
                    date=v2.started_at,
                    event="turn.started",
                    state="working",
                )

        threads: dict[tuple[str, str], ThreadStatus] = {}
        for (provider, thread, native), status in streams.items():
            if status.event is None or (native and not status.event.acp_request and status.session_id is None):
                continue
            key = provider, thread
            current = threads.get(key)
            if current is None:
                threads[key] = status
            elif (status.event.date, not native) > (current.event.date, not current.event.native):
                status.model = status.model or current.model
                status.message_questions.update(current.message_questions)
                status.question_messages = {**current.question_messages, **status.question_messages}
                threads[key] = status
            else:
                current.model = current.model or status.model
                current.message_questions.update(status.message_questions)
                current.question_messages = {**status.question_messages, **current.question_messages}

        recent = sorted(threads.items(),
                        key=lambda row: row[1].event.date)[-MAX_SESSIONS:]
        recent_thread_ids = {thread for (_, thread), _ in recent}
        titles = read_thread_titles(self.userdata, recent_thread_ids)
        models = read_thread_models(self.userdata, recent_thread_ids)
        closed_threads = read_thread_closed_at(self.userdata, recent_thread_ids)
        if closed_threads is None:
            self.retry = True
            closed_threads = {}
        for key, status in recent:
            date = status.event.date
            previous = self.reported.get(key)
            previous_context = previous[1]["context"] if previous else {}
            if not status.session_id:
                status.session_id = previous_context.get("session_id")
            if not status.cwd:
                status.cwd = previous_context.get("cwd")
            if not status.title:
                status.title = previous_context.get("title")
            thread_title = titles.get(key[1])
            if not thread_title and previous_context.get("title_source") == T3_TITLE_SOURCE:
                thread_title = previous_context.get("title")
            thread_model = models.get(key[1]) or status.model or previous_context.get("model")
            report = status.report(self.environment_id, thread_title, thread_model)
            state_name = report["status"]["state"]
            closed_info = closed_threads.get(key[1])
            suppress = False
            clear_closed = False
            if closed_info is not None:
                closed_kind, closed_at_ms = closed_info
                if closed_kind == "archived":
                    if state_name in TERMINAL_STATES or closed_at_ms == 0 or date <= closed_at_ms:
                        suppress = True
                        clear_closed = True
                elif closed_kind == "settled":
                    if state_name == "error":
                        suppress = True
                        clear_closed = True

            if not suppress and previous is None and state_name == "error":
                if (
                    (self._started_at_explicit and date < self.started_at_ms)
                    or (status.event.from_startup_file and date < self.started_at_ms)
                    or (now_ms - date > REPLAY_ERROR_GRACE_MS)
                ):
                    suppress = True

            if suppress:
                if clear_closed and previous and previous[1]["status"]["state"] != "clear":
                    clear_date = max(
                        date,
                        previous[0],
                        closed_info[1] if closed_info and closed_info[1] <= now_ms else 0,
                    )
                    clear_status = {"state": "clear"}
                    if app := previous[1]["status"].get("app"):
                        clear_status["app"] = app
                    clear_report = {
                        **previous[1],
                        "status": clear_status,
                        "context": {**previous_context, "event_name": SESSION_CLOSED_EVENT},
                    }
                    try:
                        self.submit(clear_report, observed_at=clear_date, wait_cleared_at=None)
                    except (OSError, StatusError):
                        self.retry = True
                        continue
                    self.reported.pop(key, None)
                    self.reported[key] = (clear_date, clear_report, None)
                continue

            wait_cleared_at = None
            if state_name in {"working", "error"} and not status.event.ends_wait:
                wait_cleared_at = status.wait_cleared_at
            record = (date, report, wait_cleared_at)
            if v2_unavailable and status.event.acp_request and previous and previous[0] >= date:
                continue
            if previous and (date < previous[0] or previous == record):
                continue
            try:
                self.submit(report, observed_at=date, wait_cleared_at=wait_cleared_at)
            except (OSError, StatusError):
                self.retry = True
                continue
            self.reported.pop(key, None)
            self.reported[key] = record
        while len(self.reported) > MAX_SESSIONS:
            del self.reported[next(iter(self.reported))]

    def recent_files(self, now: float) -> dict[Path, tuple[int, int, int]]:
        files = {}
        for path in self.root.glob("events.*.log*"):
            if not LOG_NAME.fullmatch(path.name) or not path.is_file():
                continue
            try:
                info = path.stat()
            except OSError:
                continue
            if info.st_mtime >= now - MAX_FILE_AGE:
                files[path] = info.st_ino, info.st_mtime_ns, info.st_size
        return dict(sorted(files.items(), key=lambda row: row[1][1])[-MAX_FILES:])
