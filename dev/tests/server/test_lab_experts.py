"""/v1/lab over HTTP, with a fake engine: the switch, the modes, the requests that ended last
by their replies' ids, and what a relaunch and a refusal leave."""

import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from dev.tests.server.test_server_recovery import RecoveringRuntime
from dev.tests.server_fixtures import (
    HarnessTestCase,
    Plan,
    anthropic_body,
    chat_body,
    responses_body,
    wait_until,
)
from server import lab as lab_api
from server import runtime as engine_runtime
from server.lab import Operation

BUILD = {"model": "test-model", "weights": "model.gguf", "weights_bytes": 7}
USE = {"counts": [[1, 2]], "share": [[0.25, 0.75]]}
DRAFTS = {"head": {"checks": 2, "drafted": 5, "accepted": 3}}
DRAFT_LIST = {"rows": 4, "changed": 1, "hash": "00ff", "ring_rows": 2}
ROWS = {"prompt_rows": 3, "generated_rows": 1, "replayed_rows": 0}


class LabEngine(RecoveringRuntime):
    """An engine whose lab counts each request that starts while its trace is on."""

    def __init__(self, *plans):
        super().__init__()
        self.plans = list(plans)
        self.mode = 0
        self.asked = []
        self.counted = {}
        self.refusal = None
        self.answer_lab = self.answer

    def submit(self, request, **events):
        call = super().submit(request, **events)
        self.counted[call.request_id] = bool(self.mode)
        return call

    def wait_ready(self, timeout=None):
        ready = super().wait_ready(timeout)
        # A fresh engine knows no mode and no request.
        self.mode = 0
        self.counted = {}
        return ready

    def entry(self, request_id):
        counted = self.counted[request_id]
        return {
            "request_id": request_id,
            "counted": counted,
            **(ROWS if counted else {}),
        }

    def answer(self, operation, arguments):
        self.asked.append((operation, arguments))
        if self.refusal is not None:
            return {"error": {"code": self.refusal, "message": "refused here"}}
        if operation == Operation.SET_EXPERT_TRACE:
            self.mode = arguments[0]
        mode = {"mode": list(lab_api.MODES)[self.mode]}
        if operation == Operation.KEPT_REQUESTS:
            return {**mode, "requests": [self.entry(each) for each in self.counted]}
        if operation == Operation.DRAFT_TOTALS:
            return {"draft_list": DRAFT_LIST, "drafts": DRAFTS}
        if operation == Operation.REQUEST_DRAFTS:
            if arguments[0] not in self.counted:
                return {"error": {"code": "request_not_kept", "message": "gone"}}
            return {"drafts": DRAFTS}
        if operation == Operation.EXPERT_TOTALS:
            return {**mode, "requests": 1, **ROWS, "prompt": USE, "generated": USE}
        if operation == Operation.REQUEST_EXPERTS:
            if arguments[0] not in self.counted:
                return {"error": {"code": "request_not_kept", "message": "gone"}}
            if arguments[2]:
                tokens = {"from": arguments[1], "count": arguments[2]}
                return {
                    **mode,
                    "request": self.entry(arguments[0]),
                    "tokens": tokens if self.mode == 2 else None,
                }
            use = USE if self.counted[arguments[0]] else None
            return {
                **mode,
                "request": self.entry(arguments[0]),
                "prompt": use,
                "generated": use,
            }
        return mode


class LabExpertsTests(HarnessTestCase):
    def serve(self, *plans, mode="off"):
        runtime = LabEngine(*plans)
        harness = self.harness(runtime, queue_size=8)
        harness.server.lab = lab_api.Lab(harness.backend, BUILD, mode)
        return harness, runtime

    def ask(self, harness, method, path, body=None, group="experts"):
        status, _, payload = harness.request(method, f"/v1/lab/{group}/{path}", body)
        return status, json.loads(payload)

    def reply(self, harness, session=None, path="/v1/chat/completions", body=None):
        headers = {"Content-Type": "application/json"}
        if session is not None:
            headers["Session-Id"] = session
        status, _, payload = harness.request("POST", path, body or chat_body(), headers)
        self.assertEqual(status, 200)
        return json.loads(payload)["id"]

    def listed(self, harness):
        status, answer = self.ask(harness, "GET", "requests")
        self.assertEqual(status, 200)
        return answer["requests"]

    def test_without_the_switch_every_path_is_unknown(self):
        runtime = LabEngine()
        harness = self.harness(runtime)
        unknown = json.loads(harness.request("GET", "/v1/no/such/path")[2])
        for method, path in lab_api.ROUTES:
            with self.subTest(method=method, path=path):
                status, _, payload = harness.request(
                    method, path, {} if method == "POST" else None
                )
                self.assertEqual((status, json.loads(payload)), (404, unknown))
        self.reply(harness)
        self.assertEqual(runtime.asked, [])

    def test_the_environment_switches_it(self):
        backend = self.harness(LabEngine()).backend
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "target"
            target.mkdir()
            for name, size in (("b-2.gguf", 5), ("b-1.gguf", 3), ("notes.txt", 9)):
                (target / name).write_bytes(bytes(size))
            for environment, mode in (
                ({}, None),
                ({"SPLASH_LAB": "0", "SPLASH_LAB_EXPERT_TRACE": "counts"}, None),
                ({"SPLASH_LAB": "1"}, "off"),
                ({"SPLASH_LAB": "1", "SPLASH_LAB_EXPERT_TRACE": "counts"}, "counts"),
                ({"SPLASH_LAB": "1", "SPLASH_LAB_EXPERT_TRACE": "loud"}, "off"),
            ):
                with (
                    self.subTest(environment=environment),
                    mock.patch.dict("os.environ", environment, clear=True),
                    mock.patch.object(lab_api, "print_status"),
                ):
                    lab = lab_api.from_environment(backend, "nano", Path(folder))
                    self.assertEqual(lab and lab.mode, mode)
                    if lab is not None:
                        self.assertEqual(
                            lab.build,
                            {
                                "model": "nano",
                                "weights": "b-1.gguf",
                                "weights_bytes": 8,
                            },
                        )

    def test_the_mode_reaches_the_engine(self):
        harness, runtime = self.serve()
        self.assertEqual(self.ask(harness, "GET", "trace")[1]["mode"], "off")
        status, answer = self.ask(harness, "POST", "trace", {"mode": "counts"})
        self.assertEqual((status, answer["mode"]), (200, "counts"))
        self.assertEqual(answer["build"], BUILD)
        self.assertEqual(
            runtime.asked[-1],
            (Operation.SET_EXPERT_TRACE, (lab_api.MODES["counts"], 0, 0)),
        )
        self.assertEqual(self.ask(harness, "GET", "trace")[1]["mode"], "counts")
        for body in ({}, {"mode": "loud"}, {"mode": 1}, {"mode": "off", "x": 1}):
            with self.subTest(body=body):
                self.assertEqual(self.ask(harness, "POST", "trace", body)[0], 400)
        self.assertEqual(runtime.mode, 1)

    def test_every_request_that_ended_is_listed_and_says_whether_it_was_counted(self):
        harness, _ = self.serve(*[Plan([[4], [4, 4]]) for _ in range(2)])
        uncounted = self.reply(harness)
        self.ask(harness, "POST", "trace", {"mode": "counts"})
        counted = self.reply(harness, session="s-1")
        first, second = self.listed(harness)
        nothing = dict.fromkeys(ROWS)
        self.assertGreaterEqual(second.pop("ended_at"), first.pop("ended_at"))
        self.assertEqual(first.pop("prompt_tokens"), second.pop("prompt_tokens"))
        self.assertEqual(
            first,
            {
                "id": uncounted,
                "session": None,
                "completion_tokens": 3,
                "counted": False,
                **nothing,
            },
        )
        self.assertEqual(
            second,
            {
                "id": counted,
                "session": "s-1",
                "completion_tokens": 3,
                "counted": True,
                **ROWS,
            },
        )
        _, answer = self.ask(harness, "POST", "usage", {"request": uncounted})
        self.assertFalse(answer["request"]["counted"])
        self.assertEqual((answer["prompt"], answer["generated"]), (None, None))
        _, answer = self.ask(harness, "POST", "usage", {"request": counted})
        self.assertEqual((answer["prompt"], answer["generated"]), (USE, USE))
        self.assertEqual(answer["request"]["generated_rows"], 1)

    def test_a_request_is_found_by_its_replys_id_or_as_the_latest(self):
        harness, _ = self.serve(mode="counts")
        first = self.reply(harness, "a")
        second = self.reply(harness, "b", "/v1/responses", responses_body())
        third = self.reply(harness, "a", "/v1/messages", anthropic_body())
        text = {"model": "test-model", "prompt": "hello"}
        fourth = self.reply(harness, None, "/v1/completions", text)
        self.assertEqual(
            [each["id"] for each in self.listed(harness)],
            [first, second, third, fourth],
        )
        for body, expected in (
            ({"request": first}, first),
            ({"request": "latest"}, fourth),
            ({"request": "latest", "session": "a"}, third),
            ({"request": "latest", "session": "b"}, second),
        ):
            with self.subTest(body=body):
                status, answer = self.ask(harness, "POST", "usage", body)
                self.assertEqual((status, answer["request"]["id"]), (200, expected))
        for body in ({"request": "chatcmpl-no"}, {"request": "latest", "session": "c"}):
            with self.subTest(body=body):
                status, answer = self.ask(harness, "POST", "usage", body)
                self.assertEqual(
                    (status, answer["error"]["code"]), (404, "request_not_kept")
                )
        for body in ({}, {"request": 5}, {"request": first, "session": 1}, {"a": 1}):
            with self.subTest(body=body):
                self.assertEqual(self.ask(harness, "POST", "usage", body)[0], 400)

    def test_a_page_of_tokens_is_asked_of_the_engine(self):
        harness, runtime = self.serve(mode="tokens")
        reply = self.reply(harness)
        for tokens, page in (
            ({"from": 500, "count": 20}, (500, 20)),
            ({"count": 1}, (0, 1)),
            ({}, (0, lab_api.TOKENS_PER_PAGE)),
        ):
            with self.subTest(tokens=tokens):
                status, answer = self.ask(
                    harness, "POST", "usage", {"request": reply, "tokens": tokens}
                )
                self.assertEqual(status, 200)
                self.assertEqual(answer["tokens"], {"from": page[0], "count": page[1]})
                self.assertEqual(answer["request"]["id"], reply)
                # The counts have an answer of their own.
                self.assertNotIn("prompt", answer)
        asked = len(runtime.asked)
        for tokens in (
            5,
            {"from": -1},
            {"from": 2**32},
            {"count": 0},
            {"count": lab_api.TOKENS_PER_PAGE + 1},
            {"count": True},
            {"to": 5},
        ):
            with self.subTest(tokens=tokens):
                body = {"request": reply, "tokens": tokens}
                self.assertEqual(self.ask(harness, "POST", "usage", body)[0], 400)
        self.assertEqual(len(runtime.asked), asked)
        self.ask(harness, "POST", "trace", {"mode": "counts"})
        _, answer = self.ask(
            harness, "POST", "usage", {"request": reply, "tokens": {"from": 0}}
        )
        self.assertIsNone(answer["tokens"])

    def test_only_the_last_64_are_listed(self):
        harness, _ = self.serve()
        ids = [self.reply(harness) for _ in range(66)]
        self.assertEqual([each["id"] for each in self.listed(harness)], ids[2:])

    def test_the_totals_say_since_when(self):
        harness, runtime = self.serve(mode="counts")
        status, before = self.ask(harness, "GET", "usage")
        self.assertEqual(status, 200)
        self.assertEqual(
            {key: before[key] for key in ("build", "mode", "prompt", "prompt_rows")},
            {"build": BUILD, "mode": "counts", "prompt": USE, "prompt_rows": 3},
        )
        status, after = self.ask(harness, "POST", "reset", {})
        self.assertEqual(status, 200)
        self.assertGreater(after["since"], before["since"])
        self.assertEqual(runtime.asked[-1][0], Operation.RESET_EXPERT_TOTALS)
        self.assertEqual(self.ask(harness, "POST", "reset", {"a": 1})[0], 400)

    def test_the_drafts_are_counted_with_the_trace_off(self):
        harness, runtime = self.serve()
        reply = self.reply(harness, "a")
        status, totals = self.ask(harness, "GET", "usage", group="drafts")
        self.assertEqual(status, 200)
        since = totals.pop("since")
        self.assertEqual(
            totals, {"build": BUILD, "draft_list": DRAFT_LIST, "drafts": DRAFTS}
        )
        # A reset is of the expert totals alone.
        self.ask(harness, "POST", "reset", {})
        self.assertEqual(
            self.ask(harness, "GET", "usage", group="drafts")[1]["since"], since
        )
        for body in ({"request": reply}, {"request": "latest", "session": "a"}):
            with self.subTest(body=body):
                status, answer = self.ask(
                    harness, "POST", "usage", body, group="drafts"
                )
                self.assertEqual(
                    (status, answer["request"]["id"], answer["drafts"]),
                    (200, reply, DRAFTS),
                )
                self.assertEqual(runtime.asked[-1][0], Operation.REQUEST_DRAFTS)
        runtime.counted = {}
        status, answer = self.ask(
            harness, "POST", "usage", {"request": reply}, group="drafts"
        )
        self.assertEqual((status, answer["drafts"]), (200, None))
        for body, expected in (
            ({"request": "chatcmpl-no"}, 404),
            ({}, 400),
            ({"request": reply, "session": 1}, 400),
            ({"request": reply, "tokens": {}}, 400),
        ):
            with self.subTest(body=body):
                status, _ = self.ask(harness, "POST", "usage", body, group="drafts")
                self.assertEqual(status, expected)

    def test_a_relaunched_engine_gets_the_mode_before_a_parked_request(self):
        parked = Plan([[4]], block=True)
        harness, runtime = self.serve(mode="off")
        self.ask(harness, "POST", "trace", {"mode": "counts"})
        old = self.reply(harness, "s")
        since = harness.server.lab.since
        runtime.plans = [parked]
        failed = engine_runtime.EngineUnhealthy("native protocol reached EOF")
        answers = []
        client = threading.Thread(
            target=lambda: answers.append(self.reply(harness, "s"))
        )
        client.start()
        # The call is listed before the server has it: a request parks once it has started.
        wait_until(lambda: parked.started.is_set() and harness.backend.active)
        runtime.fail(harness.backend)
        runtime.calls[1].complete(error=failed)
        wait_until(lambda: harness.backend.parked)
        # Not before: a request with output is not run again.
        parked.release.set()
        runtime.outcomes.put(None)
        client.join(3)
        self.assertEqual(runtime.mode, 1)
        self.assertGreater(harness.server.lab.since, since)
        # The new engine counted the re-run from its start; the old one's counters went with it.
        self.assertEqual(
            [(each["id"], each["counted"]) for each in self.listed(harness)],
            [(old, False), (answers[0], True)],
        )
        status, answer = self.ask(harness, "POST", "usage", {"request": old})
        self.assertEqual((status, answer["prompt"]), (200, None))

    def test_a_family_without_a_lab_refuses_every_call_and_serves_on(self):
        with mock.patch.object(lab_api, "print_status") as console:
            runtime = LabEngine()
            runtime.refusal = "lab_unsupported"
            harness = self.harness(runtime)
            harness.server.lab = lab_api.Lab(harness.backend, BUILD, "counts")
        self.assertIn(
            "the expert trace is not counts: refused here", console.call_args[0][0]
        )
        self.reply(harness)
        for method, path, body in (
            ("GET", "trace", None),
            ("POST", "trace", {"mode": "counts"}),
            ("GET", "requests", None),
            ("GET", "usage", None),
            ("POST", "usage", {"request": "latest"}),
            ("POST", "reset", {}),
        ):
            with self.subTest(method=method, path=path):
                status, answer = self.ask(harness, method, path, body)
                self.assertEqual(
                    (status, answer["error"]["code"]), (501, "lab_unsupported")
                )
        self.reply(harness)

    def test_a_refused_mode_is_not_asked_of_the_next_engine(self):
        harness, runtime = self.serve()
        runtime.refusal = "lab_no_memory"
        status, answer = self.ask(harness, "POST", "trace", {"mode": "counts"})
        self.assertEqual((status, answer["error"]["code"]), (503, "lab_no_memory"))
        self.assertEqual(harness.server.lab.mode, "off")

    def test_an_engine_that_is_busy_or_down_is_a_503(self):
        harness, runtime = self.serve()
        for error, code in (
            (TimeoutError("native status response timed out"), "engine_busy"),
            (engine_runtime.EngineUnhealthy("it failed"), "runtime_unavailable"),
        ):
            with (
                self.subTest(code=code),
                mock.patch.object(runtime, "lab", side_effect=error),
            ):
                status, answer = self.ask(harness, "GET", "usage")
                self.assertEqual((status, answer["error"]["code"]), (503, code))


if __name__ == "__main__":
    unittest.main()
