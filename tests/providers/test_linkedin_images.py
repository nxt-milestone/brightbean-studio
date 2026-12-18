"""LinkedIn image posts: one image posts as ``media``, several as ``multiImage``.

No network: ``_request`` and the binary upload are mocked.
"""

from unittest.mock import MagicMock, patch

from providers.linkedin import LinkedInProvider
from providers.types import PostType, PublishContent

ORG = "urn:li:organization:42"


def _response(payload=None, headers=None):
    resp = MagicMock()
    resp.json = MagicMock(return_value=payload or {})
    resp.headers = headers or {}
    return resp


def _publish(files, alt_texts):
    inits = [
        _response({"value": {"uploadUrl": f"https://upload.example/{i}", "image": f"urn:li:image:{i}"}})
        for i in range(len(files))
    ]
    with (
        patch.object(LinkedInProvider, "_request") as request,
        patch.object(LinkedInProvider, "_upload_binary") as upload,
    ):
        request.side_effect = [*inits, _response(headers={"x-restli-id": "urn:li:share:7"})]
        result = LinkedInProvider().publish_post(
            "token",
            PublishContent(
                text="Hello",
                media_files=files,
                media_alt_texts=alt_texts,
                post_type=PostType.IMAGE,
                extra={"author": ORG},
            ),
        )
    return request, upload, result


def test_one_image_posts_as_media():
    request, upload, _ = _publish(["/tmp/a.jpg"], ["A cat"])

    upload.assert_called_once_with("token", "https://upload.example/0", "/tmp/a.jpg")
    body = request.call_args_list[-1].kwargs["json"]
    assert body["content"] == {"media": {"id": "urn:li:image:0", "altText": "A cat"}}


def test_several_images_upload_each_and_post_as_multi_image():
    request, upload, result = _publish(["/tmp/a.jpg", "/tmp/b.png", "/tmp/c.jpg"], ["A", "", "C"])

    assert [c.args[2] for c in upload.call_args_list] == ["/tmp/a.jpg", "/tmp/b.png", "/tmp/c.jpg"]
    body = request.call_args_list[-1].kwargs["json"]
    assert body["content"] == {
        "multiImage": {
            "images": [
                {"id": "urn:li:image:0", "altText": "A"},
                {"id": "urn:li:image:1"},
                {"id": "urn:li:image:2", "altText": "C"},
            ]
        }
    }
    assert result.extra["image_urns"] == ["urn:li:image:0", "urn:li:image:1", "urn:li:image:2"]
