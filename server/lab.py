"""/v1/lab: what the model's lab measured, by finished request. Only a server started with SPLASH_LAB=1
serves it; without that every path here answers 404, as an unknown one does. docs/lab.md has the fields."""

from __future__ import annotations

import functools
import os
import threading
import time
from collections import deque
from enum import IntEnum

from . import json_codec
from .diagnostics import print_status
from .errors import APIError

# As many as the engine keeps (runtime/model/Lab.hpp).
KEPT_REQUESTS = 64
# A reply's id is its job's behind its API's prefix; an answer without an id is listed by the bare one.
_REPLY_PREFIXES = {
    "/v1/chat/completions": "chatcmpl-",
    "/v1/completions": "cmpl-",
    "/v1/responses": "resp_",
    "/v1/messages": "msg_",
}
_SESSION_CHARACTERS = 256


class Operation(IntEnum):
    """The values must match the engine's (LabOperation)."""

    SET_EXPERT_TRACE = 0x101
    EXPERT_TOTALS = 0x102
    KEPT_REQUESTS = 0x103
    REQUEST_EXPERTS = 0x104
    RESET_EXPERT_TOTALS = 0x105
    DRAFT_TOTALS = 0x201
    REQUEST_DRAFTS = 0x202


# The values must match the engine's (ExpertTraceMode).
MODES = {"off": 0, "counts": 1, "tokens": 2}
# The most the engine lists at once (Lab::tokensPerPage).
TOKENS_PER_PAGE = 2000

_ROWS = ("prompt_rows", "generated_rows", "replayed_rows")
_ERROR_STATUSES = {
    "lab_unsupported": 501,
    "lab_no_memory": 503,
    "lab_too_large": 413,
    "request_not_kept": 404,
}


def _build(model, model_root):
    """What served the requests: counters of two builds must not be added."""
    target = model_root / "target"
    files = sorted(target.glob("*.gguf")) or sorted(target.glob("*.safetensors"))
    return {
        "model": model,
        # The first part's name and the size of all.
        "weights": files[0].name if files else None,
        "weights_bytes": sum(file.stat().st_size for file in files),
    }


def from_environment(backend, model, model_root):
    """The lab if SPLASH_LAB is 1, tracing as SPLASH_LAB_EXPERT_TRACE says, else None."""
    if os.environ.get("SPLASH_LAB") != "1":
        return None
    mode = os.environ.get("SPLASH_LAB_EXPERT_TRACE") or "off"
    if mode not in MODES:
        print_status(
            f"Lab · SPLASH_LAB_EXPERT_TRACE is not one of {', '.join(MODES)}; "
            "the expert trace is off",
            error=True,
        )
        mode = "off"
    return Lab(backend, _build(model, model_root), mode)


class Lab:
    """The requests that ended last, by their replies' ids; the engine holds their counters by its own ids."""

    def __init__(self, backend, build, mode="off"):
        self.backend = backend
        self.build = build
        self.lock = threading.Lock()
        self.kept = deque(maxlen=KEPT_REQUESTS)
        # The mode asked for last, which every relaunched engine gets.
        self.mode = mode
        # Where the totals begin: the engine's start, or the last reset.
        self.since = 0.0
        # Where the draft counts begin, which no reset ends.
        self.started = 0.0
        self.backend.relaunched = self.attach
        self.attach()

    def attach(self):
        """Tell a fresh engine the mode. The lab only observes, so its failure is one console line."""
        self.since = self.started = time.time()
        try:
            answer = json_codec.loads(
                self.backend.runtime.lab(
                    Operation.SET_EXPERT_TRACE, (MODES[self.mode], 0, 0)
                ).json
            )
            failure = answer["error"]["message"] if "error" in answer else None
        except Exception as error:
            failure = str(error) or type(error).__name__
        if failure is not None:
            print_status(
                f"Lab · the expert trace is not {self.mode}: {failure}", error=True
            )

    def follow(self, job, path, session):
        """List the job once the engine ends it."""
        job.finished = functools.partial(
            self._finished,
            _REPLY_PREFIXES.get(path, "") + job.public_id,
            session and session[:_SESSION_CHARACTERS],
        )

    def _finished(self, reply_id, session, engine_id, result):
        entry = {
            "id": reply_id,
            "session": session,
            "ended_at": time.time(),
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
        }
        with self.lock:
            self.kept.append((engine_id, entry))

    def ask(self, operation, *arguments):
        """The engine's answer; an APIError where it refuses."""
        answer = self.backend.lab(operation, *arguments)
        if error := answer.get("error"):
            status = _ERROR_STATUSES.get(error["code"], 500)
            raise APIError(status, error["message"], error["code"])
        return answer

    def answer(self, mode, **fields):
        return {"build": self.build, "mode": mode, "since": self.since, **fields}

    def set_mode(self, mode):
        before, self.mode = self.mode, mode
        try:
            self.ask(Operation.SET_EXPERT_TRACE, MODES[mode])
        except APIError as error:
            # An engine that did not answer in time still takes the mode; one that refused it keeps its own.
            if error.code in _ERROR_STATUSES:
                self.mode = before
            raise
        return self.answer(mode)

    def requests(self):
        counted = self.ask(Operation.KEPT_REQUESTS)
        by_id = {each["request_id"]: each for each in counted["requests"]}
        with self.lock:
            kept = list(self.kept)
        return self.answer(
            counted["mode"],
            requests=[
                _listed(entry, by_id.get(engine_id)) for engine_id, entry in kept
            ],
        )

    def totals(self):
        totals = self.ask(Operation.EXPERT_TOTALS)
        return self.answer(totals.pop("mode"), **totals)

    def reset(self):
        mode = self.ask(Operation.RESET_EXPERT_TOTALS)["mode"]
        self.since = time.time()
        return self.answer(mode)

    def request(self, reply_id, session, page=None):
        """One request's counters, or a page of its output tokens, (from, count); null where the engine kept none."""
        engine_id, entry = self._find(reply_id, session)
        try:
            found = self.ask(Operation.REQUEST_EXPERTS, engine_id, *(page or ()))
        except APIError as error:
            if error.code != "request_not_kept":
                raise
            # It ended on an engine that has since been relaunched.
            found = {"mode": self.mode, "request": None}
        return self.answer(
            found["mode"],
            request=_listed(entry, found["request"]),
            **{
                name: found.get(name)
                for name in (("tokens",) if page else ("prompt", "generated"))
            },
        )

    def drafts(self):
        return {
            "build": self.build,
            "since": self.started,
            **self.ask(Operation.DRAFT_TOTALS),
        }

    def request_drafts(self, reply_id, session):
        """How the checks of one request's drafts ended; null where the engine kept none."""
        engine_id, entry = self._find(reply_id, session)
        try:
            drafts = self.ask(Operation.REQUEST_DRAFTS, engine_id)["drafts"]
        except APIError as error:
            if error.code != "request_not_kept":
                raise
            drafts = None
        return {"build": self.build, "request": entry, "drafts": drafts}

    def _find(self, reply_id, session):
        with self.lock:
            for engine_id, entry in reversed(self.kept):
                if reply_id in ("latest", entry["id"]) and session in (
                    None,
                    entry["session"],
                ):
                    return engine_id, entry
        raise APIError(
            404,
            f"no such request among the last {KEPT_REQUESTS} that ended",
            "request_not_kept",
        )


def _listed(entry, counters):
    counted = counters is not None and counters["counted"]
    return {
        **entry,
        # Whether the engine counted its experts from its start to its end.
        "counted": counted,
        **{name: counters[name] if counted else None for name in _ROWS},
    }


def _served(handler):
    """A route's handler: `handler(lab, body)` gives the answer. A refusal is no failure to log."""

    def answer(exchange, body=None, deadline=None):
        lab = exchange.server.lab
        try:
            if lab is None:
                raise APIError(404, "not found", "not_found")
            payload = handler(lab, body)
        except APIError as error:
            exchange.safe_error(error, log=False)
        else:
            exchange.send_json(200, payload)

    return answer


def _fields(body, *names):
    for name in body:
        if name not in names:
            raise APIError(400, f"{name} is not supported")
    return tuple(body.get(name) for name in names)


def _post_trace(lab, body):
    (mode,) = _fields(body, "mode")
    if not isinstance(mode, str) or mode not in MODES:
        raise APIError(400, f"mode must be one of {', '.join(MODES)}")
    return lab.set_mode(mode)


def _get_trace(lab, body):
    return lab.answer(lab.ask(Operation.KEPT_REQUESTS)["mode"])


def _page(tokens):
    if not isinstance(tokens, dict):
        raise APIError(400, 'tokens must be {"from": F, "count": C}')
    first, count = _fields(tokens, "from", "count")
    first = 0 if first is None else first
    count = TOKENS_PER_PAGE if count is None else count
    if type(first) is not int or not 0 <= first < 2**32:
        raise APIError(400, "tokens.from must be a whole number from 0")
    if type(count) is not int or not 1 <= count <= TOKENS_PER_PAGE:
        raise APIError(400, f"tokens.count must be from 1 to {TOKENS_PER_PAGE}")
    return first, count


def _named(reply_id, session):
    if not isinstance(reply_id, str):
        raise APIError(400, 'request must be a reply\'s id or "latest"')
    if session is not None and not isinstance(session, str):
        raise APIError(400, "session must be a string")
    return reply_id, session


def _post_drafts(lab, body):
    return lab.request_drafts(*_named(*_fields(body, "request", "session")))


def _post_usage(lab, body):
    reply_id, session, tokens = _fields(body, "request", "session", "tokens")
    _named(reply_id, session)
    return lab.request(reply_id, session, None if tokens is None else _page(tokens))


def _post_reset(lab, body):
    _fields(body)
    return lab.reset()


# By method and path, for the server's own table.
ROUTES = {
    ("GET", "/v1/lab/experts/trace"): _served(_get_trace),
    ("POST", "/v1/lab/experts/trace"): _served(_post_trace),
    ("GET", "/v1/lab/experts/requests"): _served(lambda lab, body: lab.requests()),
    ("GET", "/v1/lab/experts/usage"): _served(lambda lab, body: lab.totals()),
    ("POST", "/v1/lab/experts/usage"): _served(_post_usage),
    ("POST", "/v1/lab/experts/reset"): _served(_post_reset),
    ("GET", "/v1/lab/drafts/usage"): _served(lambda lab, body: lab.drafts()),
    ("POST", "/v1/lab/drafts/usage"): _served(_post_drafts),
}
