"""Requesting changes on a scheduled post, and the composer footer that offers it."""

import threading
import time
from datetime import timedelta
from unittest.mock import patch

from django.db import connection, transaction
from django.test import TransactionTestCase
from django.urls import reverse
from django.utils import timezone

from apps.approvals import services
from apps.approvals.models import ApprovalAction
from apps.approvals.test_workflow import ApprovalWorkflowBase, _make_user
from apps.calendar.models import Queue, QueueEntry
from apps.composer.models import PlatformPost, Post
from apps.members.models import WorkspaceMembership
from apps.organizations.models import Organization
from apps.publisher.engine import PublishEngine
from apps.social_accounts.models import SocialAccount
from apps.workspaces.models import Workspace


class ScheduledBase(ApprovalWorkflowBase):
    def setUp(self):
        super().setUp()
        self.when = timezone.now().replace(microsecond=0) + timedelta(days=3)
        self.second = SocialAccount.objects.create(
            workspace=self.ws,
            platform="facebook",
            account_platform_id="fb-1",
            account_name="FB",
            connection_status="connected",
        )

    def _scheduled(self, when=None, second_status=None, second_when=None):
        when = when or self.when
        post = Post.objects.create(workspace=self.ws, author=self.author, caption="Caption", scheduled_at=when)
        PlatformPost.objects.create(post=post, social_account=self.account, status="scheduled", scheduled_at=when)
        if second_status:
            PlatformPost.objects.create(
                post=post, social_account=self.second, status=second_status, scheduled_at=second_when
            )
        return post

    def _child(self, post, account=None):
        return post.platform_posts.get(social_account=account or self.account)

    def _send_back(self, post, comment="Fix the hook", children=None, user=None):
        self.client.force_login(user or self.reviewer)
        return self.client.post(
            reverse("approvals:request_changes_scheduled", kwargs={"workspace_id": self.ws.id, "post_id": post.id}),
            data={
                "comment": comment,
                "platform_post_ids": [str(pp.id) for pp in children or post.platform_posts.all()],
            },
        )


class RequestChangesOnScheduledTests(ScheduledBase):
    def test_sends_back_and_keeps_the_date(self):
        post = self._scheduled()
        queue = Queue.objects.create(workspace=self.ws, name="Q", social_account=self.account)
        QueueEntry.objects.create(queue=queue, post=post, assigned_slot_datetime=self.when)

        with (
            patch("apps.approvals.services.notify_webhook") as webhook,
            patch("apps.approvals.services.notify") as tell,
        ):
            resp = self._send_back(post)

        self.assertEqual(resp.status_code, 204)
        self.assertIn("approvalAction", self._triggers(resp))
        post.refresh_from_db()
        child = self._child(post)
        self.assertEqual((child.status, child.scheduled_at), ("changes_requested", None))
        self.assertEqual((post.scheduled_at, post.proposed_publish_at), (None, self.when))
        self.assertFalse(QueueEntry.objects.filter(post=post).exists())
        action = ApprovalAction.objects.get(post=post)
        self.assertEqual(
            (action.action, action.comment, action.user), ("changes_requested", "Fix the hook", self.reviewer)
        )
        webhook.assert_called_once()
        self.assertEqual(webhook.call_args.args[0], "post_changes_requested")
        self.assertEqual(tell.call_args.kwargs["user"], self.author)

    def test_comment_is_required(self):
        post = self._scheduled()
        resp = self._send_back(post, comment="  ")
        self.assertEqual(self._triggers(resp)["showToast"]["tone"], "error")
        self.assertEqual(self._child(post).status, "scheduled")

    def test_past_time_is_not_proposed(self):
        post = self._scheduled(when=timezone.now() - timedelta(minutes=5))
        self._send_back(post)
        post.refresh_from_db()
        self.assertIsNone(post.proposed_publish_at)

    def test_earliest_time_is_kept_across_channels(self):
        later = self.when + timedelta(days=1)
        post = self._scheduled(when=later, second_status="scheduled", second_when=self.when)
        self._send_back(post)
        post.refresh_from_db()
        self.assertEqual(post.proposed_publish_at, self.when)
        self.assertEqual({pp.status for pp in post.platform_posts.all()}, {"changes_requested"})

    def test_published_channel_is_untouched(self):
        past = timezone.now() - timedelta(days=1)
        post = self._scheduled(second_status="published", second_when=past)
        self._send_back(post, children=[self._child(post)])
        self.assertEqual(self._child(post).status, "changes_requested")
        sibling = self._child(post, self.second)
        self.assertEqual((sibling.status, sibling.scheduled_at), ("published", past))

    def test_unselected_channel_stays_scheduled(self):
        post = self._scheduled(second_status="scheduled", second_when=self.when)
        self._send_back(post, children=[self._child(post)])
        post.refresh_from_db()
        self.assertEqual(self._child(post, self.second).status, "scheduled")
        self.assertEqual((post.scheduled_at, post.proposed_publish_at), (self.when, None))
        self.assertEqual(ApprovalAction.objects.get(post=post).platform_post, self._child(post))

    def test_post_time_stays_for_a_channel_that_relies_on_it(self):
        post = self._scheduled(second_status="scheduled", second_when=None)
        self._send_back(post, children=[self._child(post)])
        post.refresh_from_db()
        self.assertEqual(post.scheduled_at, self.when)

    def test_refused_once_publishing_started(self):
        post = self._scheduled()
        post.platform_posts.update(status="publishing")
        resp = self._send_back(post)
        self.assertIn("already started", self._triggers(resp)["showToast"]["body"])
        self.assertEqual(self._child(post).status, "publishing")
        self.assertFalse(ApprovalAction.objects.filter(post=post).exists())

    def test_roles(self):
        """Neither an editor (cannot approve) nor a client (cannot edit) may do it."""
        for role in ("editor", "contributor", "client", "viewer"):
            with self.subTest(role=role):
                user = _make_user(f"{role}@example.com")
                WorkspaceMembership.objects.create(user=user, workspace=self.ws, workspace_role=role)
                post = self._scheduled()
                self.assertEqual(self._send_back(post, user=user).status_code, 403)
                self.assertEqual(self._child(post).status, "scheduled")

    def test_plain_request_changes_still_skips_scheduled_channels(self):
        """The approval queue and the client portal must not pull a post off the schedule."""
        post = self._scheduled()
        self.assertEqual(services.request_changes(post, self.reviewer, self.ws, "x"), [])
        self.assertEqual(self._child(post).status, "scheduled")

    def test_deadline_cannot_approve_it_again(self):
        post = self._scheduled()
        self._send_back(post)
        with self.assertRaises(ValueError):
            services.approve_after_deadline(post, self.reviewer, self.ws, deadline=timezone.now() - timedelta(hours=1))


class ChannelEndpointTests(ScheduledBase):
    def test_cannot_send_back_a_scheduled_channel_without_the_dialog(self):
        """The per-channel endpoint takes no comment and would leave the time and queue slot behind."""
        post = self._scheduled()
        child = self._child(post)
        self.client.force_login(self.reviewer)
        resp = self.client.post(
            reverse(
                "composer:transition_platform_post",
                kwargs={"workspace_id": self.ws.id, "post_id": post.id, "platform_post_id": child.id},
            ),
            {"target_status": "changes_requested"},
        )
        self.assertEqual(resp.status_code, 400)
        child.refresh_from_db()
        self.assertEqual((child.status, child.scheduled_at), ("scheduled", self.when))


class RetryAfterSendBackTests(ScheduledBase):
    def test_retry_skips_a_post_sent_back_after_the_query(self):
        past = timezone.now() - timedelta(minutes=5)
        post = self._scheduled(when=past, second_status="scheduled", second_when=past)
        post.platform_posts.update(retry_count=1, next_retry_at=past)
        published = []

        def publish(engine, pp):
            # While the first retry runs, a reviewer sends the other channel back.
            published.append(pp.id)
            others = post.platform_posts.exclude(id=pp.id).filter(status="scheduled")
            services.request_changes_on_scheduled(
                post, self.reviewer, self.ws, "Stop", platform_post_ids=[o.id for o in others]
            )
            return {}

        with patch.object(PublishEngine, "_publish_platform_post", autospec=True, side_effect=publish):
            PublishEngine()._process_retries()

        self.assertEqual(len(published), 1)
        self.assertEqual(
            sorted(post.platform_posts.values_list("status", flat=True)), ["changes_requested", "publishing"]
        )


class ComposerFooterTests(ScheduledBase):
    def setUp(self):
        super().setUp()
        self.ws.approval_workflow_mode = "optional"
        self.ws.save()

    def _compose(self, post, user=None):
        self.client.force_login(user or self.reviewer)
        url = reverse("composer:compose_edit", kwargs={"workspace_id": self.ws.id, "post_id": post.id})
        return self.client.get(url).content.decode()

    def test_scheduled(self):
        html = self._compose(self._scheduled())
        self.assertIn("Save changes", html)
        self.assertNotIn("Save Draft</span>", html)
        self.assertIn('data-action-label="Reschedule"', html)
        self.assertIn("$dispatch('open-request-changes-modal')", html)
        self.assertIn("The planned date stays as a proposal.", html)

    def test_scheduled_with_a_published_channel_says_the_date_is_not_kept(self):
        post = self._scheduled(second_status="scheduled", second_when=self.when)
        url = reverse("composer:compose_edit", kwargs={"workspace_id": self.ws.id, "post_id": post.id})
        self.client.force_login(self.reviewer)
        html = self.client.get(url, {"account": str(self.account.id)}).content.decode()
        self.assertIn("The planned date isn't kept", html)
        self.assertEqual(html.count('name="platform_post_ids"'), 1)

    def test_non_approver_gets_no_request_changes(self):
        self.assertNotIn("open-request-changes-modal", self._compose(self._scheduled(), user=self.author))

    def test_draft_footer_is_unchanged(self):
        html = self._compose(self._post("draft"))
        self.assertIn("Save Draft</span>", html)
        self.assertIn('value="submit_for_approval"', html)
        self.assertIn('data-action-label="Schedule Post"', html)
        self.assertNotIn("open-request-changes-modal", html)

    def test_submit_only_appears_for_a_new_channel_where_nothing_is_a_draft(self):
        """Hidden while it would do nothing, back as soon as a channel without a row is ticked."""
        for status in ("scheduled", "pending_review", "pending_client", "on_hold", "failed"):
            with self.subTest(status=status):
                html = self._compose(self._post(status))
                self.assertIn('value="submit_for_approval"', html)
                self.assertIn(f"selectedAccounts.some(id => !'{self.account.id}'.includes(id))", html)

    def test_new_channel_on_a_scheduled_post_can_be_submitted(self):
        post = self._scheduled()
        self.client.force_login(self.reviewer)
        self.client.post(
            reverse("composer:save_post_edit", kwargs={"workspace_id": self.ws.id, "post_id": post.id}),
            {
                "action": "submit_for_approval",
                "caption": post.caption,
                "selected_accounts": f"{self.account.id},{self.second.id}",
            },
        )
        self.assertEqual(self._child(post).status, "scheduled")
        self.assertEqual(self._child(post, self.second).status, "pending_review")

    def test_reschedule_only_when_every_shown_channel_is_scheduled(self):
        """The action also schedules draft and sent-back channels, so it must say so."""
        for status in ("draft", "changes_requested"):
            with self.subTest(status=status):
                html = self._compose(self._scheduled(second_status=status))
                self.assertIn('data-action-label="Schedule Post"', html)
                self.assertNotIn("Reschedule", html)


class PublisherRaceTests(TransactionTestCase):
    """Real second connection: the publisher claims the row while we wait for its lock."""

    def test_waits_for_the_publisher_and_then_refuses(self):
        ws = Workspace.objects.create(organization=Organization.objects.create(name="Org"), name="WS")
        user = _make_user("r@example.com")
        account = SocialAccount.objects.create(workspace=ws, platform="facebook", account_platform_id="1")
        post = Post.objects.create(workspace=ws, author=user, caption="C", scheduled_at=timezone.now())
        pp = PlatformPost.objects.create(post=post, social_account=account, status="scheduled")
        locked = threading.Event()

        def publisher():
            try:
                with transaction.atomic():
                    row = PlatformPost.objects.select_for_update().get(id=pp.id)
                    locked.set()
                    time.sleep(0.5)
                    row.status = "publishing"
                    row.save(update_fields=["status"])
            finally:
                connection.close()

        thread = threading.Thread(target=publisher)
        thread.start()
        self.assertTrue(locked.wait(5))
        with self.assertRaisesMessage(ValueError, "already started"):
            services.request_changes_on_scheduled(post, user, ws, "Stop", platform_post_ids=[pp.id])
        thread.join()
        pp.refresh_from_db()
        self.assertEqual(pp.status, "publishing")
