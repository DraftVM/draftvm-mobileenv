"""The OpenEnv server's edges and the verifiers adapter's failure paths: the platforms
a server serves, the bodies it refuses, the connections it holds, the episodes it keeps, and a reward that the
platform, not the patch, decided.

    python3 -I mobileenv/tests/openenv_server_edges_test.py
"""

from __future__ import annotations

import http.client
import json
import socket
import sys
import threading
import time
import unittest
import urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rlfixtures
import openenv_server as srv
import verifier as vf
import verifiers_adapter as va
from openenv_server_test import FakeGrader, call

GOLD_CALC = rlfixtures.CALC + "\n\n" + rlfixtures.GOLD


class InfraGrader(FakeGrader):
    def grade(self, task, platform, patch):
        r = super().grade(task, platform, patch)
        r.infra_error, r.infra_reason = True, "Unable to boot"
        r.reward, r.reason = vf.score(r)
        return r


class EdgesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.r = rlfixtures.TaskRepo()
        cls.r.write_task("01-ios-calc", platforms=("ios",), reports={"ios": "xcresult"})
        cls.r.write_task("03-rn-calc", platforms=("ios", "android"), reports={"ios": "jest-json", "android": "jest-json"})
        cls.tasks = vf.load_tasks(cls.r.tasks)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.r.close()

    def start(self, grader=None, **kw) -> str:
        self.env = srv.MobileCodingEnv(self.tasks, grader or FakeGrader(), **kw)
        self.httpd = srv.serve(self.env, "127.0.0.1", 0, None)
        self.addCleanup(rlfixtures.serve_in_thread(self.httpd))
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        return self.url

    def test_a_server_serves_only_its_platforms(self) -> None:
        u = self.start(platforms=("android",))
        self.assertEqual(call(u + "/metadata")[1]["tasks"],
                         [{"task_id": "03-rn-calc", "platforms": ["android"], "difficulty": "easy"}])
        self.assertEqual(call(u + "/reset", "POST", {"task_id": "01-ios-calc"})[0], 422)
        self.assertEqual(call(u + "/reset", "POST", {"task_id": "03-rn-calc", "platform": "ios"})[0], 422)
        st, r = call(u + "/reset", "POST", {"task_id": "03-rn-calc"})
        self.assertEqual((st, r["metadata"]["platform"]), (200, "android"))
        for seed in range(4):
            self.assertEqual(call(u + "/reset", "POST", {"seed": seed})[1]["metadata"]["platform"], "android")
        self.assertEqual(call(u + "/verify", "POST", {"task_id": "03-rn-calc", "platform": "ios", "patch": ""})[0], 422)

    def test_bodies_that_are_not_what_they_claim_are_refused(self) -> None:
        g = FakeGrader()
        u = self.start(grader=g)
        # JSON carries a lone surrogate, which UTF-8 has none of: the verifier's to score 0.0, as LocalGrader would
        lone = {"task_id": "03-rn-calc", "patch": "\ud800"}
        self.assertEqual(call(u + "/verify", "POST", lone)[0], 200)
        eid = call(u + "/reset", "POST", {"task_id": "03-rn-calc"})[1]["metadata"]["episode_id"]
        st, _ = call(u + "/step", "POST", {"episode_id": eid, "action": {"type": "submit_patch", "patch": "\udfff"}})
        self.assertEqual((st, len(g.calls)), (200, 2))
        with socket.create_connection(self.httpd.server_address, timeout=10) as s:
            s.sendall(b"POST /verify HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: -1\r\n\r\n")
            self.assertIn(b" 400 ", s.recv(200).split(b"\r\n")[0] + b" ")
        # a chunked body was read as {}, so a seed picked the task, and its chunk was read as a request
        with socket.create_connection(self.httpd.server_address, timeout=10) as s:
            s.sendall(b"POST /reset HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                      b"Transfer-Encoding: chunked\r\n\r\n19\r\n{\"task_id\": \"03-rn-calc\"}\r\n0\r\n\r\n")
            self.assertIn(b" 411 ", s.recv(200).split(b"\r\n")[0] + b" ")
        self.assertEqual(call(u + "/reset", "POST", {"task_id": ["03-rn-calc"]})[0], 422)  # no key

    def test_a_web_page_cannot_submit_to_a_server_without_a_token(self) -> None:
        # a page's cross-site POST is text/plain, sent with no preflight, and a DNS-rebound one names the page's host:
        # neither is answered or graded; this machine's names are
        g = FakeGrader()
        self.start(grader=g)
        port = self.httpd.server_address[1]
        body = json.dumps({"task_id": "03-rn-calc", "patch": "def mul"}).encode()

        def status(host: str, ctype: str) -> tuple[int, str | None]:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            self.addCleanup(c.close)
            c.request("POST", "/verify", body, {"Host": host, "Content-Type": ctype})
            resp = c.getresponse()
            resp.read()  # a body left unread makes the close a reset, which the server's thread logs
            return resp.status, resp.getheader("Connection")

        # a refusal ends the connection and says so: the body it left unread is never read as a request
        self.assertEqual(status(f"127.0.0.1:{port}", "text/plain"), (415, "close"))
        self.assertEqual(status(f"rebind.evil.example:{port}", "application/json"), (401, "close"))
        self.assertEqual(g.calls, [])
        for host in (f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"):
            self.assertEqual(status(host, "application/json"), (200, None), host)
        self.assertEqual(len(g.calls), 3)

    def test_a_refused_patch_scores_zero_through_either_grader(self) -> None:
        # an over-cap or lone-surrogate reply is a 0.0 to learn from, never a raise a trainer drops
        remote = va.RemoteGrader("http://127.0.0.1:9", token="")  # nothing listens there: no request is sent
        local = va.LocalGrader(self.r.host(), self.r.tasks)
        for reply in ("```diff\n" + "+" * (vf.MAX_PATCH_BYTES + 1) + "\n```", "```diff\n\ud800\n```"):
            self.assertEqual((remote.reward(reply, "03-rn-calc", "android"), local.reward(reply, "03-rn-calc", "android")),
                             (0.0, 0.0))

    def test_a_patch_at_its_cap_fits_the_body_however_escaped(self) -> None:
        u = self.start()
        patch = "\x01" * vf.MAX_PATCH_BYTES  # six bytes each once JSON-escaped, \u0001
        self.assertEqual(call(u + "/verify", "POST", {"task_id": "03-rn-calc", "patch": patch})[0], 200)
        self.assertEqual(vf.refused_patch(patch), "")  # a refused patch is a 200 too: at the cap it is read

    def test_a_request_sent_a_byte_at_a_time_is_cut_at_its_deadline(self) -> None:
        # a byte every 0.2 s keeps each read inside its timeout: only a deadline on the whole request ends it, here 1 s
        # against the 100 s the trickle would take, judged at 20 s
        for name, value in (("REQUEST_READ_S", 1), ("CONNECTION_TIMEOUT_S", 5)):
            self.addCleanup(setattr, srv, name, getattr(srv, name))
            setattr(srv, name, value)
        self.start()
        t0 = time.monotonic()
        with socket.create_connection(self.httpd.server_address, timeout=1) as s:
            s.sendall(b"POST /verify HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                      b"Content-Length: 500\r\n\r\n")
            closed = False
            while not closed and time.monotonic() - t0 < 20:
                try:
                    s.sendall(b" ")
                    s.settimeout(0.2)
                    closed = s.recv(1) == b""
                except TimeoutError:
                    pass
                except OSError:
                    closed = True
        self.assertTrue(closed, "the trickle held the connection for 20 s")
        self.assertLess(time.monotonic() - t0, 10)
        self.assertEqual(call(self.url + "/health")[0], 200)  # and the server still answers

    def test_a_grade_longer_than_the_read_deadline_still_answers(self) -> None:
        # the deadline is the request's reading only: a grade takes its own hour
        self.addCleanup(setattr, srv, "REQUEST_READ_S", srv.REQUEST_READ_S)
        srv.REQUEST_READ_S = 1
        done = threading.Event()
        threading.Timer(3, done.set).start()  # the grade waits on it: 3 s, past the 1 s deadline
        u = self.start(grader=FakeGrader(gate=done))
        self.assertEqual(call(u + "/verify", "POST", {"task_id": "03-rn-calc", "patch": "def mul"})[0], 200)

    def test_connections_past_the_cap_are_closed_unread(self) -> None:
        old = srv.MAX_CONNECTIONS
        srv.MAX_CONNECTIONS = 2
        self.addCleanup(setattr, srv, "MAX_CONNECTIONS", old)
        u = self.start()
        idle = [socket.create_connection(self.httpd.server_address, timeout=10) for _ in range(2)]
        try:  # accepted in the order they connect, so these two hold both places
            with self.assertRaises((urllib.error.URLError, ConnectionError, http.client.HTTPException)):
                call(u + "/health")
        finally:
            for s in idle:
                s.close()
        end, st = time.monotonic() + 30, 0
        while st != 200 and time.monotonic() < end:  # each place back once its handler sees the close
            try:
                st = call(u + "/health")[0]
            except (urllib.error.URLError, ConnectionError, http.client.HTTPException):
                time.sleep(0.05)
        self.assertEqual(st, 200)

    def test_the_oldest_episode_is_dropped_past_the_cap(self) -> None:
        u = self.start(max_episodes=2)
        eids = [call(u + "/reset", "POST", {"task_id": "03-rn-calc"})[1]["metadata"]["episode_id"] for _ in range(3)]
        submit = {"type": "submit_patch", "patch": "def mul"}
        self.assertEqual(call(u + "/step", "POST", {"episode_id": eids[0], "action": submit})[0], 404)
        self.assertEqual(call(u + "/step", "POST", {"episode_id": eids[2], "action": submit})[0], 200)
        self.assertEqual(len(self.env.episodes), 2)

    def test_a_reward_the_platform_decided_raises_in_the_adapter(self) -> None:
        u = self.start(grader=InfraGrader())
        with self.assertRaises(vf.InfraError):
            va.RemoteGrader(u, token="").reward("```diff\ndef mul\n```", "03-rn-calc", "android")


class RemoteGraderTest(unittest.TestCase):
    def test_a_token_goes_over_https_or_to_this_machine_only(self) -> None:
        with self.assertRaises(ValueError):
            va.RemoteGrader("http://10.0.0.5:8000", token="t")
        va.RemoteGrader("http://10.0.0.5:8000", token="")  # no token, nothing to leak
        va.RemoteGrader("http://127.0.0.1:8000", token="t")

    def test_a_redirect_is_an_error_and_takes_the_token_nowhere(self) -> None:
        url, seen, stop = rlfixtures.redirect_to_recorder()
        self.addCleanup(stop)
        with self.assertRaises(urllib.error.HTTPError):
            va.RemoteGrader(url, token="t").verdict("", "03-rn-calc", "android")
        self.assertEqual(seen, [])


class LocalGraderTest(unittest.TestCase):
    def test_concurrent_rewards_take_their_own_slots_and_infra_raises(self) -> None:
        r = rlfixtures.TaskRepo()
        self.addCleanup(r.close)
        r.write_task("02-android-calc", platforms=("android",), reports={"android": "junit"})
        g = va.LocalGrader(r.host(), tasks_root=r.tasks, slots=2)
        reply = f"```diff\n{r.patch({'calc.py': GOLD_CALC})}```"
        slots = r.work / "slots" / "02-android-calc" / "android"
        with g.local.slots.take(("02-android-calc", "android")) as held:  # another reward holds the first slot
            self.assertEqual(held, 0)
            self.assertEqual(g.reward(reply, "02-android-calc", "android"), 1.0)
        self.assertEqual(sorted(p.name for p in slots.iterdir() if p.is_dir()), ["slot1"])
        down = va.LocalGrader(r.host(PATH="/nonexistent"), tasks_root=r.tasks)
        with self.assertRaises(vf.InfraError):
            down.reward(reply, "02-android-calc", "android")


if __name__ == "__main__":
    unittest.main()
