"""get_post_images returns what a post looks like as MCP image blocks."""

from __future__ import annotations

import base64
import io
import json
import shutil
import subprocess

import pytest
from django.core.files.base import ContentFile
from PIL import Image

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


@pytest.fixture(autouse=True)
def _media_root(settings, tmp_path):
    settings.MEDIA_ROOT = tmp_path / "media"


def _image(color, fmt="PNG", size=(1200, 1500)):
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format=fmt)
    return buffer.getvalue()


@pytest.fixture
def post_with(workspace, organization, social_account, user):  # noqa: F811
    from apps.composer.models import PlatformPost, Post, PostMedia
    from apps.media_library.models import MediaAsset

    def make(*files):
        post = Post.objects.create(workspace=workspace, author=user, caption="x")
        PlatformPost.objects.create(post=post, social_account=social_account)
        for position, (name, media_type, data) in enumerate(files):
            asset = MediaAsset.objects.create(
                organization=organization,
                workspace=workspace,
                filename=name,
                media_type=media_type,
                file=ContentFile(data, name=name),
            )
            PostMedia.objects.create(post=post, media_asset=asset, position=position)
        return post

    return make


def _call(client, **args):
    response = client.post(
        MCP_URL, data=json.dumps(_tool_call_msg("get_post_images", args)), content_type="application/json"
    )
    return response.json()


def _pictures(body):
    return [
        Image.open(io.BytesIO(base64.b64decode(block["data"])))
        for block in body["result"]["content"]
        if block["type"] == "image"
    ]


@pytest.mark.django_db
class TestGetPostImages:
    def test_images_come_scaled_down_in_posting_order(self, client_with_token, post_with):  # noqa: F811
        post = post_with(("a.png", "image", _image("red")), ("b.png", "image", _image("blue")))
        first, second = _pictures(_call(client_with_token, post_id=str(post.id)))
        assert first.size == (720, 900)
        assert first.getpixel((10, 10))[0] > 200 and second.getpixel((10, 10))[2] > 200

    def test_number_returns_one_image_and_is_checked(self, client_with_token, post_with):  # noqa: F811
        post = post_with(("a.png", "image", _image("red")), ("b.png", "image", _image("blue")))
        (only,) = _pictures(_call(client_with_token, post_id=str(post.id), number=2))
        assert only.getpixel((10, 10))[2] > 200
        assert "between 1 and 2" in _call(client_with_token, post_id=str(post.id), number=3)["error"]["message"]

    def test_unreadable_file_is_named_and_does_not_hide_the_others(self, client_with_token, post_with):  # noqa: F811
        post = post_with(("broken.png", "image", b"nope"), ("b.png", "image", _image("blue")))
        body = _call(client_with_token, post_id=str(post.id))
        assert len(_pictures(body)) == 1
        assert "broken.png" in body["result"]["content"][0]["text"]

    def test_post_of_an_account_outside_the_key_is_not_found(self, client_with_token, workspace):  # noqa: F811
        from apps.composer.models import PlatformPost, Post
        from apps.social_accounts.models import SocialAccount

        other = SocialAccount.objects.create(
            workspace=workspace, platform="linkedin_personal", account_platform_id="other", account_name="Other"
        )
        post = Post.objects.create(workspace=workspace, caption="x")
        PlatformPost.objects.create(post=post, social_account=other)
        assert _call(client_with_token, post_id=str(post.id))["error"]["message"] == "Post not found"

    @pytest.mark.skipif(not shutil.which("pdftoppm"), reason="poppler-utils not installed")
    def test_pdf_gives_every_page(self, client_with_token, post_with):  # noqa: F811
        buffer = io.BytesIO()
        pages = [Image.new("RGB", (600, 750), color) for color in ("red", "blue", "green")]
        pages[0].save(buffer, format="PDF", save_all=True, append_images=pages[1:])
        post = post_with(("doc.pdf", "document", buffer.getvalue()))
        pictures = _pictures(_call(client_with_token, post_id=str(post.id)))
        assert len(pictures) == 3
        assert pictures[1].getpixel((10, 10))[2] > 200

    @pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
    def test_video_gives_stills_from_start_to_end(self, client_with_token, post_with, tmp_path):  # noqa: F811
        path = tmp_path / "v.mp4"
        source = "testsrc=duration=6:size=360x640:rate=10"
        subprocess.run(["ffmpeg", "-f", "lavfi", "-i", source, str(path)], check=True, capture_output=True)
        post = post_with(("v.mp4", "video", path.read_bytes()))
        body = _call(client_with_token, post_id=str(post.id))
        assert len(_pictures(body)) == 6
        assert "5.5s of 6.0s" in body["result"]["content"][-2]["text"]
