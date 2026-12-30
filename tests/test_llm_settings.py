import asyncio
from io import BytesIO
import json
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from fastapi import HTTPException

from backend.app import app
from backend.coach import ChatRequest, CoachModel, coach_chat
from backend.llm_settings import configured_model


PATH = "/api/settings/llm"
ADDRESS = "https://model.example.invalid/v1"
FAKE_KEY = "unit-test-only"
LOCAL_HOST = "127.0.0.1:8000"


def request(method="GET", path=PATH, data=None, *, peer="127.0.0.1",
            host=LOCAL_HOST, origin=None, extra_headers=()):
    async def dispatch():
        messages = []
        body = json.dumps(data).encode() if data is not None else b""
        headers = [(b"host", host.encode()), (b"content-type", b"application/json")]
        if method != "GET":
            headers.append((b"origin", (origin if origin is not None else "http://" + host).encode()))
        headers.extend(extra_headers)
        scope = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1", "method": method, "scheme": "http",
            "path": path, "raw_path": path.encode(), "query_string": b"",
            "root_path": "", "headers": headers, "client": (peer, 25000),
            "server": ("127.0.0.1", 8000),
        }

        async def receive():
            return {"type": "http.request", "body": body, "more_body": False}

        async def send(message):
            messages.append(message)

        await app(scope, receive, send)
        response = next(message for message in messages if message["type"] == "http.response.start")
        payload = b"".join(message.get("body", b"") for message in messages[1:])
        return response["status"], json.loads(payload)

    return asyncio.run(dispatch())


def draft(url=ADDRESS, model="qwen-test", **fields):
    return {"baseUrl": url, "model": model, **fields}


class ModelSettingsTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.file = Path(directory) / "llm" / "settings.json"
        self.enterContext(patch("backend.llm_settings.SETTINGS_PATH", self.file))
        self.enterContext(patch.dict(os.environ, {
            "CUEMASTER_LLM_BASE_URL": "",
            "CUEMASTER_LLM_MODEL": "",
            "CUEMASTER_LLM_API_KEY": "",
        }))

    def test_saved_profile_is_reloaded_and_secret_never_returned(self):
        self.assertFalse(request()[1]["aiCoachEnabled"])
        status, saved = request("PUT", data=draft(ADDRESS + "/chat/completions/", apiKey=FAKE_KEY))
        self.assertEqual(status, 200)
        self.assertEqual(saved["baseUrl"], ADDRESS)
        self.assertTrue(saved["hasApiKey"])
        self.assertNotIn(FAKE_KEY, json.dumps(saved))
        self.assertNotIn("apiKey", saved)
        self.assertEqual(saved, request()[1])
        self.assertTrue(self.file.exists())
        if os.name == "posix":
            self.assertEqual(stat.S_IMODE(self.file.stat().st_mode), 0o600)

        # The reader reconstructs the effective profile from disk on each call.
        self.assertEqual(configured_model().api_key, FAKE_KEY)
        self.assertEqual(configured_model().url, ADDRESS + "/chat/completions")
        self.assertEqual(request("GET", "/api/table")[1]["aiCoachRevision"], saved["aiCoachRevision"])
        with patch("backend.llm_settings._environment_revision", "fresh-process"):
            self.assertEqual(request()[1], saved)

    def test_same_address_can_keep_key_and_new_address_drops_it(self):
        self.assertEqual(request("PUT", data=draft(apiKey=FAKE_KEY))[0], 200)
        status, saved = request("PUT", data=draft(model="renamed", apiKey=""))
        self.assertEqual(status, 200)
        self.assertTrue(saved["hasApiKey"])
        self.assertEqual(configured_model().api_key, FAKE_KEY)
        for url in ("https://other.example.invalid/v1", ADDRESS):
            status, saved = request("PUT", data=draft(url))
            self.assertEqual(status, 200)
            self.assertFalse(saved["hasApiKey"])
            self.assertEqual(configured_model().api_key, "")

    def test_environment_fallback_and_reference_key(self):
        os.environ.update(CUEMASTER_LLM_BASE_URL=ADDRESS, CUEMASTER_LLM_MODEL="env-model",
                          CUEMASTER_LLM_API_KEY=FAKE_KEY)
        original = request()[1]
        self.assertEqual(original["source"], "environment")
        self.assertEqual(request("PUT", data=draft())[0], 200)
        self.assertEqual(configured_model().api_key, FAKE_KEY)
        self.assertNotIn(FAKE_KEY, self.file.read_text())
        request("PUT", data=draft("http://127.0.0.1:11434/v1"))
        self.assertEqual(configured_model().api_key, "")
        request("PUT", data=draft())
        self.assertEqual(configured_model().api_key, "")
        status, restored = request("DELETE")
        self.assertEqual(status, 200)
        self.assertEqual(restored["source"], "environment")
        self.assertEqual(restored["model"], "env-model")
        self.assertNotEqual(restored["aiCoachRevision"], original["aiCoachRevision"])
        self.assertFalse(self.file.exists())

    def test_connection_uses_only_probe_and_preserves_saved_settings(self):
        request("PUT", data=draft(apiKey=FAKE_KEY))
        saved = self.file.read_bytes()
        body = json.dumps({"choices": [{"message": {"content": '{"ok":true}'}}]}).encode()
        with patch("backend.coach.urlopen", return_value=BytesIO(body)) as send:
            status, result = request("POST", PATH + "/test", draft())
            self.assertEqual((status, result["status"]), (200, "ok"))
        probe = send.call_args.args[0]
        self.assertEqual(send.call_args.kwargs["timeout"], 60)
        payload = json.loads(probe.data)
        self.assertEqual(json.loads(payload["messages"][1]["content"]), {"test": "connection"})
        self.assertEqual(probe.get_header("Authorization"), "Bearer " + FAKE_KEY)
        with patch("backend.coach.urlopen", return_value=BytesIO(body)) as send:
            self.assertEqual(request("POST", PATH + "/test", draft("https://other.example.invalid"))[0], 200)
            self.assertIsNone(send.call_args.args[0].get_header("Authorization"))
        self.assertEqual(self.file.read_bytes(), saved)

    def test_connection_failure_status_excludes_provider_error(self):
        failures = [
            (HTTPError(ADDRESS, 401, FAKE_KEY, {}, BytesIO()), "auth"),
            (TimeoutError(FAKE_KEY), "timeout"),
        ]
        for error, expected in failures:
            with self.subTest(expected=expected), patch("backend.coach.urlopen", side_effect=error):
                status, result = request("POST", PATH + "/test", draft(apiKey=FAKE_KEY))
                self.assertEqual((status, result["status"]), (200, expected))
                self.assertNotIn(FAKE_KEY, json.dumps(result))
        with patch("backend.coach.urlopen", return_value=BytesIO(b'{"unexpected":true}')):
            self.assertEqual(request("POST", PATH + "/test", draft())[1]["status"], "invalid_response")
        self.assertFalse(self.file.exists())

    def test_local_host_and_request_origin_required(self):
        for options in (
            {"peer": "192.168.1.24"},
            {"host": "example.invalid"},
            {"extra_headers": [(b"x-forwarded-for", b"127.0.0.1")]},
        ):
            with self.subTest(options=options):
                self.assertEqual(request(**options)[0], 403)
                self.assertEqual(request("PUT", data=draft(apiKey=FAKE_KEY), **options)[0], 403)
                self.assertFalse(request("GET", "/api/table", **options)[1]["llmSettingsAvailable"])
        self.assertEqual(request("POST", PATH + "/test", draft(), origin="https://elsewhere.invalid")[0], 403)
        self.assertEqual(request(host="localhost:5173")[0], 200)
        self.assertEqual(request("PUT", data=draft(), host="localhost:5173")[0], 200)
        self.assertEqual(request(host="[::1]:8000", peer="::1")[0], 200)

    def test_invalid_request_and_failed_write_preserve_current_profile(self):
        request("PUT", data=draft(apiKey=FAKE_KEY))
        saved = self.file.read_bytes()
        status, result = request("PUT", data=draft("file:///tmp/invalid", apiKey={"secret": FAKE_KEY}))
        self.assertEqual(status, 422)
        self.assertNotIn(FAKE_KEY, json.dumps(result))
        with patch("backend.llm_settings.os.replace", side_effect=PermissionError):
            self.assertEqual(request("PUT", data=draft(model="new"))[0], 503)
        self.assertEqual(self.file.read_bytes(), saved)
        self.assertEqual(list(self.file.parent.iterdir()), [self.file])

    def test_chat_from_previous_profile_needs_new_context(self):
        request_data = ChatRequest(contextId="a" * 32, message="旧球形的问题")
        with patch("backend.coach.get_context", return_value=SimpleNamespace(model_revision="old")):
            with self.assertRaises(HTTPException) as error:
                coach_chat(request_data, None, CoachModel(ADDRESS, "another", "", "new"))
        self.assertEqual(error.exception.status_code, 410)


if __name__ == "__main__":
    unittest.main()
