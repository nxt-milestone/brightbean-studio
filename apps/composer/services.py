"""Composer service helpers.

Where reusable "build me a post" logic lives so it can be called from the
HTMX-driven composer view *and* from the Agent API without duplicating
state-machine semantics.

The Phase 1 helper ``sync_post_scheduled_at`` keeps ``Post.scheduled_at``
in sync with the earliest per-platform ``PlatformPost.scheduled_at``;
the Phase 2 additions wrap ``Post`` + ``PlatformPost`` creation and
status transitions so audit + idempotency live in one place.
"""

from __future__ import annotations

import copy
import datetime as dt
import uuid
from collections.abc import Iterable
from typing import Any


def sync_post_scheduled_at(post):
    """Keep ``Post.scheduled_at`` in sync with the earliest child time.

    Three cases:

    * Some children have a ``scheduled_at`` → set parent to the min.
    * No children have a ``scheduled_at`` AND parent has one cached →
      clear the parent so listings, calendars, and Coalesce fallbacks
      don't keep showing the post as scheduled. This branch covers the
      "agent cancels the last scheduled child" flow — without it,
      ``Post.scheduled_at`` lingered at the old value and the post
      kept appearing as scheduled in the UI.
    * No children, parent already null → no-op.

    A post that gains a committed schedule also drops any draft-stage
    ``proposed_publish_at``: this is the chokepoint the scheduling paths flow
    through (``create_post``, ``transition_platform_post`` for the REST
    ``/schedule`` route and the MCP ``schedule_draft`` tool, and the PATCH
    re-time which calls this after saving), so the suggestion and a real
    schedule never coexist. The ``scheduled_at`` aggregate logic is unchanged —
    the publisher's ``Coalesce(scheduled_at, post__scheduled_at)`` fallback
    depends on it — so only the proposal clear is added here. The one path that
    commits a child WITHOUT a ``scheduled_at`` (the composer's per-account chip
    endpoint) clears the proposal itself rather than routing through here, to
    avoid disturbing that aggregate.
    """
    times = list(post.platform_posts.exclude(scheduled_at__isnull=True).values_list("scheduled_at", flat=True))
    if not times:
        if post.scheduled_at is not None:
            post.scheduled_at = None
            post.save(update_fields=["scheduled_at", "updated_at"])
        return
    earliest = min(times)
    update_fields = []
    if post.scheduled_at != earliest:
        post.scheduled_at = earliest
        update_fields.append("scheduled_at")
    if post.proposed_publish_at is not None:
        post.proposed_publish_at = None
        update_fields.append("proposed_publish_at")
    if update_fields:
        post.save(update_fields=[*update_fields, "updated_at"])


# ---------------------------------------------------------------------------
# Labels and review safety net, shared by the composer and the Agent API
# ---------------------------------------------------------------------------


def sync_workspace_tags(workspace, tag_names):
    """Ensure Tag records exist for all given tag names in a workspace."""
    from apps.composer.models import Tag

    if not tag_names:
        return
    existing = set(Tag.objects.for_workspace(workspace.id).filter(name__in=tag_names).values_list("name", flat=True))
    new_tags = [Tag(workspace=workspace, name=name) for name in tag_names if name not in existing]
    if new_tags:
        Tag.objects.bulk_create(new_tags, ignore_conflicts=True)


def resolve_category(workspace, name: str | None):
    """Return the workspace's ``ContentCategory`` called ``name``.

    ``None`` or ``""`` mean "no category". Categories are workspace-unique by
    name, so callers can address them by the label people see in the UI. An
    unknown name raises ``ValueError`` rather than creating one: categories
    drive calendar colours and queues, so they stay a deliberate settings
    choice.
    """
    from apps.composer.models import ContentCategory

    if not name:
        return None
    try:
        return ContentCategory.objects.get(workspace=workspace, name=name)
    except ContentCategory.DoesNotExist as exc:
        known = list(ContentCategory.objects.filter(workspace=workspace).values_list("name", flat=True))
        raise ValueError(f"Unknown category {name!r}; this workspace has {known}.") from exc


# Instagram settings that change what goes out as much as the caption does: a
# feed post turned Story, an invited co-author, the AI label, the Reel cover.
_INSTAGRAM_REVIEWED_SETTINGS = ("post_type", "collaborators", "is_ai_generated", "video_cover_timestamp_ms")


def base_content_snapshot(post):
    """Reviewable content used to detect edits to an approved post.

    The shared text and each platform's own media (published in place of the
    post's attachments, which already send the post back for review when they
    change), plus each Instagram row's reviewed settings keyed by row.
    Compare snapshots with ``reviewable_content_changed``, not ``!=``.
    """
    own_media = (
        sorted(
            (str(pp.social_account_id), tuple(pp.media_override_ids))
            for pp in post.platform_posts.exclude(platform_specific_media=None).only(
                "social_account_id", "platform_specific_media"
            )
            if pp.media_override_ids
        )
        if post.pk
        else []
    )
    instagram = {
        pp_id: tuple((key, (extra or {}).get(key)) for key in _INSTAGRAM_REVIEWED_SETTINGS)
        for pp_id, extra in post.platform_posts.filter(
            social_account__platform__in=("instagram", "instagram_login")
        ).values_list("id", "platform_extra")
    }
    text = (post.title, post.caption, post.first_comment, tuple(post.tags or []), tuple(own_media))
    return text, instagram


def reviewable_content_changed(post, orig):
    """Whether ``post`` no longer matches the ``base_content_snapshot`` ``orig``.

    Instagram settings count only on rows that existed when ``orig`` was taken:
    adding or removing a channel is not an edit to what was approved, as it
    isn't for the text either.
    """
    if orig is None:
        return False
    orig_text, orig_instagram = orig
    text, instagram = base_content_snapshot(post)
    if text != orig_text:
        return True
    return any(pp_id in instagram and instagram[pp_id] != settings for pp_id, settings in orig_instagram.items())


def revert_approved_to_review(post):
    """Option A: editing an approved post's content sends it back for re-approval.

    Silently reverts any ``approved`` children to ``pending_review`` so edited
    content can't publish without a fresh review. (The explicit "Resubmit for
    review" button additionally notifies reviewers; this is the safety net for
    plain saves/autosaves.) Returns the reverted children.
    """
    from apps.composer.models import PlatformPost

    reverted = []
    for pp in post.platform_posts.all():
        if pp.status == "approved" and pp.can_transition_to("pending_review"):
            pp.transition_to("pending_review")
            pp.save(update_fields=[*PlatformPost.TRANSITION_FIELDS, "updated_at"])
            reverted.append(pp)
    return reverted


# ---------------------------------------------------------------------------
# Phase 2 — Agent-API-facing post creation
# ---------------------------------------------------------------------------


_INITIAL_STATUSES = {"draft", "scheduled"}


def create_post(
    *,
    workspace,
    social_account,
    caption: str,
    media_asset_ids: Iterable[Any] | None = None,
    title: str = "",
    first_comment: str = "",
    internal_notes: str = "",
    scheduled_at: dt.datetime | None = None,
    proposed_publish_at: dt.datetime | None = None,
    author=None,
    status: str = "draft",
    platform_overrides: dict[Any, dict[str, str | None]] | None = None,
    tags: list[str] | None = None,
    category=None,
    instagram: dict | None = None,
):
    """Create a ``Post`` + one ``PlatformPost`` for ``social_account``.

    The canonical service-layer entry point for the Agent API. The
    composer's HTMX-driven ``save_post`` view will be refactored to call
    this in a follow-up; for now both code paths coexist and only the
    API uses it.

    Contract:

    * ``status`` must be one of ``draft`` or ``scheduled``. Other
      states (``approved``, ``publishing``, …) are produced only via
      explicit transitions through ``transition_platform_post``.
    * If ``status='scheduled'``, ``scheduled_at`` is required and must
      be in the future. The publisher polls every ~15 s; a past
      ``scheduled_at`` is accepted and will fire on the very next tick,
      but the caller almost certainly meant "now-ish" so we leave the
      decision to them.
    * ``proposed_publish_at`` is an optional draft-stage suggestion. It is
      stored as-is regardless of ``status`` and carries no future-time
      requirement — it never reaches the publisher.
    * ``social_account.workspace_id`` must equal ``workspace.id``. The
      caller (auth class / view) already enforced scope, but we
      double-check here so anyone reaching the service directly can't
      bypass it.
    * Media assets are attached in order by their position in
      ``media_asset_ids``. They must already live in the workspace's
      media library.
    * ``tags`` must already be normalized; ``category`` is a
      ``ContentCategory`` of the same workspace (see ``resolve_category``).
    * ``instagram`` is Reel music/cover, checked by ``instagram_reel_options``
      and stored in the child's ``platform_extra["instagram"]``.

    Returns the persisted ``Post`` with one ``PlatformPost`` child.
    """
    from django.db import transaction

    from apps.composer.models import PlatformPost, Post, PostMedia
    from apps.media_library.models import MediaAsset

    if status not in _INITIAL_STATUSES:
        raise ValueError(
            f"create_post can only initialise status in {sorted(_INITIAL_STATUSES)}; "
            f"got {status!r}. Use transition_platform_post for other states."
        )
    if status == "scheduled" and scheduled_at is None:
        raise ValueError("status='scheduled' requires scheduled_at.")
    if social_account.workspace_id != workspace.id:
        raise ValueError(f"SocialAccount {social_account.id} is not in workspace {workspace.id}.")
    if category is not None and category.workspace_id != workspace.id:
        raise ValueError(f"Category {category.id} is not in workspace {workspace.id}.")

    # Refuse to queue work against a connection the platform itself has
    # rejected. ``failed`` rows still count against the platform quota
    # (see ``QUOTA_CONSUMING_STATUSES`` in apps/api/limits.py), so each
    # silently-scheduled post against a disconnected/errored account
    # would burn one slot without ever publishing. Forcing an explicit
    # error here makes the agent reconnect first.
    if getattr(social_account, "needs_reconnect", False):
        raise ValueError(
            f"SocialAccount {social_account.id} is in connection_status "
            f"{social_account.connection_status!r}; reconnect it before scheduling."
        )

    if status == "scheduled":
        _require_approval_gate_passes(workspace)

    media_ids = list(media_asset_ids or [])
    # Pull and validate all referenced assets in a single query — fail
    # closed if any ID is missing or belongs to a different workspace.
    #
    # Normalize every id to a ``UUID`` for keying/lookup so all caller shapes
    # match identically: UUID objects (REST, coerced by Pydantic) and UUID
    # *strings* in any form (MCP, off the JSON-RPC wire — including uppercase or
    # braced). A raw string never compares equal to a UUID key, so without this
    # MCP-supplied assets are wrongly rejected as "not found in workspace".
    asset_map: dict[uuid.UUID, MediaAsset] = {}
    resolved: list[tuple[Any, uuid.UUID | None]] = []
    if media_ids:

        def _to_uuid(value):
            try:
                return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))
            except (ValueError, TypeError, AttributeError):
                return None

        resolved = [(mid, _to_uuid(mid)) for mid in media_ids]
        found = list(MediaAsset.objects.filter(id__in=[u for _, u in resolved if u is not None], workspace=workspace))
        asset_map = {a.id: a for a in found}
        missing = [mid for mid, u in resolved if u is None or u not in asset_map]
        if missing:
            raise ValueError(f"Media asset(s) not found in workspace {workspace.id}: {missing}")

    if status == "scheduled":
        # A new post has no platform_extra, so a Pinterest pin has no board
        # yet and is refused here: it can be created as a draft, given a
        # board in the composer, and scheduled from there.
        reason = publish_blocker(
            social_account,
            media_types=usable_media_types(asset_map.values()),
        )
        if reason:
            raise ValueError(reason)

    override = (platform_overrides or {}).get(social_account.id) or {}
    reel = instagram_reel_options(
        social_account,
        instagram or {},
        media_types=[asset_map[u].media_type for _, u in resolved if u is not None and asset_map[u].file],
    )

    with transaction.atomic():
        post = Post.objects.create(
            workspace=workspace,
            author=author,
            title=title,
            caption=caption,
            first_comment=first_comment,
            internal_notes=internal_notes,
            scheduled_at=scheduled_at if status == "scheduled" else None,
            # A proposal is plain draft metadata — keep it independent of
            # ``status`` (unlike ``scheduled_at``, which only exists once the
            # post is committed to the publisher).
            proposed_publish_at=proposed_publish_at,
            tags=list(tags or []),
            category=category,
        )
        sync_workspace_tags(workspace, tags)
        # Each override field is independent: ``None`` (or omitted)
        # means "no platform-specific override; fall back to the post
        # value via ``PlatformPost.effective_*``". Any string —
        # including ``""`` — is treated as an explicit override.
        PlatformPost.objects.create(
            post=post,
            social_account=social_account,
            status=status,
            scheduled_at=scheduled_at if status == "scheduled" else None,
            platform_specific_title=override.get("title"),
            platform_specific_caption=override.get("caption"),
            platform_specific_first_comment=override.get("first_comment"),
            platform_extra={"instagram": reel} if reel else {},
        )
        for position, (_mid, u) in enumerate(resolved):
            # ``u`` is validated non-None and present in ``asset_map`` above
            # (the ``missing`` check raises otherwise); narrow for mypy.
            assert u is not None
            PostMedia.objects.create(
                post=post,
                media_asset=asset_map[u],
                position=position,
            )

    # Keep the aggregate column consistent — the publisher polls
    # PlatformPost directly so this is just for listings/UI, but the
    # composer view code relies on it.
    sync_post_scheduled_at(post)
    return post


def transition_platform_post(
    platform_post,
    target_status: str,
    *,
    scheduled_at: dt.datetime | None = None,
):
    """Apply a state-machine transition and persist.

    Wraps ``PlatformPost.transition_to`` (which only mutates the model
    in memory) with the persistence + side-effects the API needs:

    * Save the new status.
    * On ``scheduled``, set ``scheduled_at`` if provided, and sync the
      aggregate ``Post.scheduled_at`` column.
    * On ``draft``, clear ``scheduled_at`` so the row stops being a
      target for the publisher's polling query.

    Raises ``ValueError`` (from ``transition_to``) if the transition
    isn't in ``VALID_TRANSITIONS``.
    """
    from django.db import transaction

    from apps.composer.models import PlatformPost

    # Approval workflow gate — Codex review (PR #53) flagged that the
    # ``POST /posts/{id}/schedule`` route reached this function with
    # ``target_status="scheduled"`` and bypassed the approval check
    # ``create_post`` enforces. The gate belongs here so EVERY path that
    # promotes a draft to scheduled (REST `/schedule` route, any future
    # MCP transition tool, the composer's HTMX `transition_platform_post`
    # view) is covered.
    # A child that is already ``approved`` has passed the workflow (in the
    # two-stage mode only the client's sign-off leaves it there), so scheduling
    # it is the step after approval, as in the composer.
    if target_status == "scheduled":
        if platform_post.status != "approved":
            _require_approval_gate_passes(platform_post.post.workspace)
        require_publishable(platform_post)

    with transaction.atomic():
        platform_post.transition_to(target_status)
        # Always include ``updated_at`` — Django docs: when ``update_fields``
        # is explicit, ``auto_now`` fields are NOT touched unless listed.
        # Without this every API/MCP-driven transition would leave
        # ``PlatformPost.updated_at`` frozen at creation time, breaking
        # any "modified since X" sync and ORDER BY updated_at view.
        # TRANSITION_FIELDS covers everything transition_to writes (the retry
        # budget and the publish handle, not just status), so the REST/MCP
        # scheduling path persists the same reset the composer does.
        update_fields = {*PlatformPost.TRANSITION_FIELDS, "updated_at"}
        if target_status == "scheduled":
            if scheduled_at is not None:
                platform_post.scheduled_at = scheduled_at
                update_fields.add("scheduled_at")
        elif target_status == "draft":
            if platform_post.scheduled_at is not None:
                platform_post.scheduled_at = None
                update_fields.add("scheduled_at")
            # A drafted child is no longer queued — drop its QueueEntry so the
            # slot frees as a gap. Covers cancel / unschedule paths that would
            # otherwise orphan the row with a stale assigned_slot_datetime.
            from apps.calendar.models import QueueEntry

            QueueEntry.objects.filter(
                post=platform_post.post,
                queue__social_account=platform_post.social_account,
            ).delete()
        elif target_status == "published":
            update_fields.add("published_at")  # set by transition_to
        platform_post.save(update_fields=list(update_fields))

    sync_post_scheduled_at(platform_post.post)
    return platform_post


def clone_post(post, *, author=None):
    """Create a fresh DRAFT duplicate of *post* (Clone / Repost).

    Copies caption, title, first comment, internal notes, tags, category, every
    per-platform override (``platform_specific_*`` + ``platform_extra``) and all
    media attachments. The copy starts as a ``draft`` with no schedule, so a
    published (or any) post can be re-edited and re-queued without touching the
    original. ``author`` defaults to the source author.
    """
    from django.db import transaction

    from apps.composer.models import PlatformPost, Post, PostMedia
    from apps.social_accounts.youtube_compliance import authored_youtube_settings

    with transaction.atomic():
        new_post = Post.objects.create(
            workspace=post.workspace,
            author=author or post.author,
            title=(f"Copy of {post.title}" if post.title else ""),
            caption=post.caption,
            first_comment=post.first_comment,
            internal_notes=post.internal_notes,
            tags=post.tags,
            category=post.category,
        )
        children = list(post.platform_posts.all())
        if children:
            PlatformPost.objects.bulk_create(
                [
                    PlatformPost(
                        post=new_post,
                        social_account=pp.social_account,
                        status="draft",
                        platform_specific_title=pp.platform_specific_title,
                        platform_specific_caption=pp.platform_specific_caption,
                        platform_specific_first_comment=pp.platform_specific_first_comment,
                        platform_specific_media=copy.deepcopy(pp.platform_specific_media),
                        platform_extra=copy.deepcopy(
                            authored_youtube_settings(pp.platform_extra)
                            if pp.social_account.platform == "youtube"
                            else pp.platform_extra or {}
                        ),
                    )
                    for pp in children
                ]
            )
        media = list(post.media_attachments.all())
        if media:
            PostMedia.objects.bulk_create(
                [
                    PostMedia(
                        post=new_post,
                        media_asset=pm.media_asset,
                        position=pm.position,
                        alt_text=pm.alt_text,
                        platform_overrides=copy.deepcopy(pm.platform_overrides),
                    )
                    for pm in media
                ]
            )
    return new_post


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


#: Workspace approval modes that BLOCK a direct draft → scheduled
#: transition. The composer's HTMX path routes around this via a
#: separate ``submit_for_approval`` action; the Agent API surface uses
#: the same service layer so the constraint lives here once.
_APPROVAL_MODES_BLOCKING_DIRECT_SCHEDULE = frozenset({"required_internal", "required_internal_and_client"})


def _require_approval_gate_passes(workspace) -> None:
    """Raise ``ValueError`` if the workspace forbids direct scheduling.

    Drafts are always allowed (they're explicit save-for-later);
    scheduling implies "ready to publish," which is exactly what the
    approval workflow gates.
    """
    if getattr(workspace, "approval_workflow_mode", "none") in _APPROVAL_MODES_BLOCKING_DIRECT_SCHEDULE:
        raise ValueError(
            "Workspace requires approval before scheduling; create the post as a "
            "draft and route it through the approval workflow."
        )


def usable_media_types(assets) -> set[str]:
    """The media types among ``assets`` the publisher will actually upload.

    It skips an attachment whose asset has no stored file, so one of those
    can't satisfy a platform that needs media — or a video.
    """
    return {asset.media_type for asset in assets if asset.file}


def _usable_attachments():
    """``PostMedia`` rows ``usable_media_types`` would count, as a queryset."""
    from apps.composer.models import PostMedia

    return PostMedia.objects.exclude(media_asset__file="")


def post_media_types(post, *, excluding=None) -> set[str]:
    """``usable_media_types`` for ``post``'s attachments, in one query.

    ``excluding`` (a ``PostMedia``) answers for the post as it would be once
    that attachment is removed.
    """
    attachments = _usable_attachments().filter(post_id=post.pk)
    if excluding is not None:
        attachments = attachments.exclude(pk=excluding.pk)
    return set(attachments.values_list("media_asset__media_type", flat=True).distinct())


def platform_post_media_types(platform_post, *, base_media_types=None) -> set[str]:
    """``usable_media_types`` for what ``platform_post`` will actually publish.

    A platform with its own media (``platform_specific_media``) is judged on
    that, not on the post's attachments. ``base_media_types`` is the post's
    answer when the caller already has it (``media_types_by_post``), so rows
    without an override cost no extra query. An override whose assets are all
    gone counts as none, as it does in the publisher.
    """
    override_assets = platform_post.media_override_assets()
    if override_assets:
        return usable_media_types(override_assets)
    if base_media_types is not None:
        return base_media_types
    return post_media_types(platform_post.post)


def media_types_by_post(post_ids) -> dict:
    """``post_media_types`` for many posts in one query; absent ids have none."""
    by_post: dict = {}
    rows = _usable_attachments().filter(post_id__in=post_ids).values_list("post_id", "media_asset__media_type")
    for post_id, media_type in rows.distinct():
        by_post.setdefault(post_id, set()).add(media_type)
    return by_post


def media_blocker(social_account, *, media_types) -> str:
    """Why ``social_account`` can't publish a post with these media, or "".

    TikTok and YouTube publish only video; Instagram and Pinterest need an
    image or a video. Their providers refuse anything else before calling out.
    """
    from apps.media_library.models import MediaAsset
    from providers import is_video_only, requires_media

    platform = social_account.get_platform_display()
    if is_video_only(social_account.platform) and MediaAsset.MediaType.VIDEO not in media_types:
        return f"{platform} can only publish videos. Add a video to this post before scheduling it."
    if requires_media(social_account.platform) and not media_types:
        return f"{platform} needs an image or a video. Add one to this post before scheduling it."
    return ""


def publish_blocker(social_account, *, media_types, platform_extra: dict | None = None) -> str:
    """Why a post can't publish to ``social_account`` as it stands, or "".

    The one statement of this rule. The publisher checks it before calling a
    platform, and every path that schedules a post checks it first so the user
    hears about it then rather than after the post's other platforms have gone
    out. Only failures that are certain before the platform is ever called: the
    media a platform can't do without (``media_blocker``), and a pin with no
    board, which our own Pinterest provider refuses.
    """
    reason = media_blocker(social_account, media_types=media_types)
    if reason:
        return reason
    if social_account.platform == "pinterest" and not (platform_extra or {}).get("board_id"):
        return "Pinterest needs a board for every pin. Choose one for this post in the composer before scheduling it."
    return ""


def require_publishable(platform_post, *, media_types=None) -> None:
    """Raise ``ValueError`` if ``platform_post`` is certain to fail at publish time.

    ``media_types`` is the post's attachments' answer, letting a caller checking
    many rows get it for all of them in one query (``media_types_by_post``)
    instead of one per row. A row with its own media is judged on that instead.
    """
    media_types = platform_post_media_types(platform_post, base_media_types=media_types)
    reason = publish_blocker(
        platform_post.social_account,
        media_types=media_types,
        platform_extra=platform_post.platform_extra,
    )
    if reason:
        raise ValueError(reason)


def media_change_blocker(post, *, media_types_after) -> str:
    """Why a media change would strand a scheduled row, or "".

    Scheduling checks the post as it stood then; this stops the media a
    platform needs being taken away afterwards — the video from a TikTok post,
    the last image from a pin — which would leave the row queued to fail. Only
    rows already ``scheduled`` count; anything else is checked again when it is
    scheduled.
    """
    from apps.composer.models import PlatformPost
    from providers import is_video_only

    children = post.platform_posts.filter(status=PlatformPost.Status.SCHEDULED).select_related("social_account")
    for child in children:
        # A platform with its own media never publishes the post's attachments,
        # so changing them can't strand it (unless every asset of its own is gone).
        if child.media_override_assets():
            continue
        if media_blocker(child.social_account, media_types=media_types_after):
            platform = child.social_account.get_platform_display()
            need = "a video" if is_video_only(child.social_account.platform) else "an image or a video"
            return (
                f"This post is scheduled to {platform}, which needs {need} on it. "
                f"Keep one on the post, or unschedule it for {platform} first."
            )
    return ""


# ---------------------------------------------------------------------------
# Instagram Reels: music and cover (``platform_extra["instagram"]``)
# ---------------------------------------------------------------------------


def instagram_reel_options(social_account, options: dict, *, media_types: list[str]) -> dict:
    """Check Reel music/cover ``options`` for ``social_account``; returns what to store.

    ``media_types`` is the post's usable media in order. Only a post that goes
    out as a Reel takes them — a single video on an Instagram account connected
    through Facebook Login — because Meta silently ignores parameters a
    container does not use. Empty options always pass (nothing to store).
    Raises ``ValueError`` with a sentence for the caller.
    """
    from apps.media_library.models import MediaAsset

    options = {k: v for k, v in options.items() if v is not None}
    if not options:
        return {}
    if social_account.platform == "instagram_login":
        raise ValueError(
            "Music and covers need the Instagram account connected through Facebook Login: "
            "Meta's Audio API is not available to Instagram Login accounts."
        )
    if social_account.platform != "instagram":
        raise ValueError("`instagram` (music and cover) is for Instagram accounts only.")
    if media_types != [MediaAsset.MediaType.VIDEO]:
        raise ValueError(
            "Music and covers go on Instagram Reels only: the post needs exactly one video and no other media."
        )
    if "cover_media_id" in options:
        cover = MediaAsset.objects.filter(
            id=options["cover_media_id"], workspace_id=social_account.workspace_id
        ).first()
        # Meta fetches the cover itself and takes JPEG.
        if cover is None or not cover.file or cover.mime_type != "image/jpeg":
            raise ValueError("cover_media_id must be a JPEG image in this workspace's media library.")
        options["cover_media_id"] = str(cover.id)
    return options


def set_instagram_options(post, options: dict | None, *, media_types: list[str] | None = None) -> bool:
    """Store Reel music/cover on ``post``'s children; ``{}`` clears them.

    ``options=None`` keeps what is stored but checks it again against
    ``media_types`` (the post's media after a change; defaults to its current
    media). Every child is checked before any is written. Returns whether
    anything changed, so an approved post can go back to review.
    """
    if media_types is None:
        media_types = list(
            _usable_attachments()
            .filter(post_id=post.pk)
            .order_by("position")
            .values_list("media_asset__media_type", flat=True)
        )
    changes = []
    for pp in post.platform_posts.select_related("social_account"):
        current = (pp.platform_extra or {}).get("instagram") or {}
        wanted = instagram_reel_options(
            pp.social_account, current if options is None else options, media_types=media_types
        )
        if wanted != current:
            changes.append((pp, wanted))
    for pp, wanted in changes:
        extra = {k: v for k, v in (pp.platform_extra or {}).items() if k != "instagram"}
        if wanted:
            extra["instagram"] = wanted
        pp.platform_extra = extra
        pp.save(update_fields=["platform_extra", "updated_at"])
    return bool(changes)


def annotate_channel_media(posts, workspace) -> None:
    """Tell review surfaces what media each channel of each post will publish.

    Sets ``post.channel_media`` to ``None`` when every channel publishes the
    post's attachments (what those surfaces already show). Otherwise to one
    ``{"channels", "assets", "own"}`` group per distinct media set, in channel
    order, so a reviewer approves the media that goes live: e.g. Facebook with
    the post's 1:1 image, Instagram with its own 4:5. Also sets
    ``post.lead_media_asset``: the post's first attachment, else the first asset
    a channel publishes of its own.

    Expects ``platform_posts__social_account`` and
    ``media_attachments__media_asset`` prefetched; the overrides of every post
    resolve in one query.
    """
    from apps.composer.models import resolve_media_assets

    override_ids = list(
        dict.fromkeys(aid for post in posts for pp in post.platform_posts.all() for aid in pp.media_override_ids)
    )
    by_id = {str(a.id): a for a in resolve_media_assets(override_ids, workspace)} if override_ids else {}
    for post in posts:
        shared = [pm.media_asset for pm in post.media_attachments.all()]
        children = list(post.platform_posts.all())
        platform_counts: dict[str, int] = {}
        for pp in children:
            platform_counts[pp.social_account.platform] = platform_counts.get(pp.social_account.platform, 0) + 1
        groups: dict[tuple, dict] = {}
        has_own = False
        for pp in children:
            own = [by_id[aid] for aid in pp.media_override_ids if aid in by_id]
            has_own = has_own or bool(own)
            assets = own or shared
            account = pp.social_account
            label = account.get_platform_display()
            if platform_counts[account.platform] > 1:
                label = f"{label} · {account.account_name}"
            group = groups.setdefault(
                (bool(own), tuple(str(a.id) for a in assets)), {"channels": [], "assets": assets, "own": bool(own)}
            )
            group["channels"].append(label)
        post.channel_media = (
            [{**group, "channels": ", ".join(group["channels"])} for group in groups.values()] if has_own else None
        )
        post.lead_media_asset = (
            shared[0]
            if shared
            else next((group["assets"][0] for group in (post.channel_media or []) if group["assets"]), None)
        )
