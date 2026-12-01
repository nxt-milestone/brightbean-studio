"""PDF first-page thumbnails, and the library's "Unused" filter + cleanup."""

import io
import shutil
from datetime import timedelta

import pytest
from django.core.files.base import ContentFile
from django.test import TestCase
from django.urls import reverse
from django.utils import timezone
from PIL import Image

from apps.accounts.models import User
from apps.composer.models import Post, PostMedia
from apps.media_library.models import MediaAsset
from apps.media_library.services import sweep_orphaned_media
from apps.media_library.tasks import process_media_asset
from apps.members.models import OrgMembership, WorkspaceMembership
from apps.organizations.models import Organization
from apps.workspaces.models import Workspace


@pytest.mark.skipif(not shutil.which("pdftoppm"), reason="poppler-utils not installed")
@pytest.mark.django_db
def test_pdf_gets_a_first_page_thumbnail(organization, user):
    buf = io.BytesIO()
    Image.new("RGB", (300, 400), (200, 30, 30)).save(buf, format="PDF")
    workspace = Workspace.objects.create(name="Docs WS", organization=organization)
    media = MediaAsset.objects.create(
        organization=organization,
        workspace=workspace,
        uploaded_by=user,
        filename="deck.pdf",
        media_type=MediaAsset.MediaType.DOCUMENT,
        mime_type="application/pdf",
    )
    media.file.save("deck.pdf", ContentFile(buf.getvalue()), save=True)

    process_media_asset.now(str(media.id))

    media.refresh_from_db()
    assert media.processing_status == MediaAsset.ProcessingStatus.COMPLETED
    assert media.thumbnail


class UnusedMediaTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(email="o@example.com", password="x", tos_accepted_at=timezone.now())
        self.org = Organization.objects.create(name="Org")
        self.workspace = Workspace.objects.create(organization=self.org, name="WS")
        OrgMembership.objects.create(user=self.user, organization=self.org, org_role=OrgMembership.OrgRole.OWNER)
        WorkspaceMembership.objects.create(
            user=self.user, workspace=self.workspace, workspace_role=WorkspaceMembership.WorkspaceRole.OWNER
        )
        self.client.force_login(self.user)
        old = timezone.now() - timedelta(days=30)

        self.used = self._asset("used.png", created_at=old)
        post = Post.objects.create(workspace=self.workspace, author=self.user, caption="hi")
        PostMedia.objects.create(post=post, media_asset=self.used)
        self.unused = self._asset("old-draft.png", created_at=old)
        self.starred = self._asset("keeper.png", created_at=old, is_starred=True)
        self.fresh = self._asset("just-uploaded.png")
        self.shared = self._asset("shared.png", created_at=old, workspace=None)

    def _asset(self, name, created_at=None, workspace="default", **extra):
        asset = MediaAsset.objects.create(
            organization=self.org,
            workspace=self.workspace if workspace == "default" else workspace,
            filename=name,
            media_type=MediaAsset.MediaType.IMAGE,
            file_size=10,
            **extra,
        )
        asset.file.save(name, ContentFile(b"x"), save=True)
        if created_at:
            MediaAsset.objects.filter(pk=asset.pk).update(created_at=created_at)
        return asset

    def test_unused_view_lists_unreferenced_unstarred_workspace_files(self):
        resp = self.client.get(reverse("media_library:index", kwargs={"workspace_id": self.workspace.id}) + "?unused=1")
        assert resp.status_code == 200
        assert {a.id for a in resp.context["page"]} == {self.unused.id, self.fresh.id}
        assert b"deleted automatically 14 days after upload" in resp.content

    def test_daily_sweep_keeps_starred_files(self):
        sweep_orphaned_media()
        remaining = set(MediaAsset.objects.values_list("id", flat=True))
        assert remaining == {self.used.id, self.starred.id, self.fresh.id}
