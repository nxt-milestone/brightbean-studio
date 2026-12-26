"""analyze_link hands a link to the configured n8n webhook; the HTTP call is mocked."""

from __future__ import annotations

import json
import threading
from unittest.mock import patch

import httpx
import pytest

from apps.mcp import handlers
from apps.mcp.tests.test_review_fixes import (  # noqa: F401 - pytest fixtures
    MCP_URL,
    _tool_call_msg,
    client_with_token,
    issued_key,
    organization,
    owner_memberships,
    social_account,
    user,
    workspace,
)

HOOK = "https://n8n.example.test/webhook/analyse"
LINK = "https://www.tiktok.com/@someone/video/1"


@pytest.fixture(autouse=True)
def _configured(settings):
    settings.LINK_ANALYSIS_URL = HOOK
    settings.NOTIFICATION_WEBHOOK_TOKEN = "secret-token"


@pytest.fixture
def post():
    with patch.object(handlers.httpx, "post") as mock:
        mock.return_value = httpx.Response(200, json={"plattform": "tiktok", "bereits_analysiert": False})
        yield mock


def _call(client, url=LINK):
    message = _tool_call_msg("analyze_link", {"url": url})
    return client.post(MCP_URL, data=json.dumps(message), content_type="application/json").json()


def _text(body):
    return body["result"]["content"][0]["text"]


@pytest.mark.django_db
class TestAnalyzeLink:
    def test_result_is_passed_on_and_token_goes_only_to_the_hook(self, client_with_token, post):  # noqa: F811
        body = _call(client_with_token)
        assert body["result"]["isError"] is False
        assert json.loads(_text(body)) == {"plattform": "tiktok", "bereits_analysiert": False}
        assert post.call_args.args == (HOOK,)
        assert post.call_args.kwargs["json"] == {"url": LINK}
        assert post.call_args.kwargs["headers"] == {"X-Webhook-Token": "secret-token"}
        assert "follow_redirects" not in post.call_args.kwargs

    @pytest.mark.parametrize("status", [400, 422, 502])
    def test_error_text_of_the_workflow_is_passed_on(self, client_with_token, post, status):  # noqa: F811
        post.return_value = httpx.Response(status, json={"error": "Diese Plattform geht nicht."})
        body = _call(client_with_token)
        assert body["result"]["isError"] is True
        assert _text(body) == "Diese Plattform geht nicht."

    @pytest.mark.parametrize(
        "response", [httpx.Response(504, text="<html>"), httpx.Response(302), httpx.Response(200, text="ok")]
    )
    def test_unusable_answer_is_a_tool_error(self, client_with_token, post, response):  # noqa: F811
        post.return_value = response
        body = _call(client_with_token)
        assert body["result"]["isError"] is True
        assert f"HTTP {response.status_code}" in _text(body)

    def test_timeout_says_to_call_again_and_frees_the_slot(self, client_with_token, post):  # noqa: F811
        post.side_effect = httpx.ReadTimeout("slow")
        for _ in range(3):
            assert "again with the same link" in _text(_call(client_with_token))

    def test_unreachable_service_does_not_leak_the_token(self, client_with_token, post, caplog):  # noqa: F811
        post.side_effect = httpx.LocalProtocolError("Illegal header value b'secret-token'")
        body = _call(client_with_token)
        assert "could not be reached" in _text(body)
        assert "secret-token" not in json.dumps(body) + caplog.text

    def test_third_call_at_once_is_told_busy(self, client_with_token, post, monkeypatch):  # noqa: F811
        slots = threading.BoundedSemaphore(2)
        monkeypatch.setattr(handlers, "_LINK_ANALYSIS_SLOTS", slots)
        slots.acquire()
        assert _call(client_with_token)["result"]["isError"] is False
        slots.acquire()
        assert "Busy" in _text(_call(client_with_token))
        assert post.call_count == 1

    @pytest.mark.parametrize("name", ["LINK_ANALYSIS_URL", "NOTIFICATION_WEBHOOK_TOKEN"])
    def test_missing_setting_is_named_as_not_set_up(self, client_with_token, post, settings, name):  # noqa: F811
        setattr(settings, name, "")
        assert "not set up" in _text(_call(client_with_token))
        post.assert_not_called()

    def test_needs_create_posts(self, client_with_token, post):  # noqa: F811
        from apps.members.models import WorkspaceMembership

        with patch.object(WorkspaceMembership, "effective_permissions", new={}):
            assert _call(client_with_token)["error"]["message"] == "Permission denied: create_posts"
        post.assert_not_called()

    @pytest.mark.parametrize("url", ["http://example.com/p", "https://", "https://[", "tiktok.com/x", ""])
    def test_bad_link_is_refused_before_any_call(self, client_with_token, post, url):  # noqa: F811
        assert "https://" in _call(client_with_token, url)["error"]["message"]
        post.assert_not_called()

    def test_too_long_link_is_refused_by_the_schema(self, client_with_token, post):  # noqa: F811
        assert "too long" in _call(client_with_token, "https://x.de/" + "a" * 2000)["error"]["message"]
        post.assert_not_called()
