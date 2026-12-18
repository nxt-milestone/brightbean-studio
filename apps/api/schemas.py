"""Pydantic request/response shapes for the Agent API.

Kept small on purpose: agents will rely on the auto-generated OpenAPI
spec at ``/api/v1/docs``, so every field needs a sensible description.

We deliberately don't expose internal fields like ``workspace_id`` in
request bodies — workspace scope comes from the bearer token, never
from client-supplied JSON. This is the same confused-deputy defence
Postiz uses.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING, Literal

from ninja import Field, Schema
from pydantic import ConfigDict, field_serializer, model_validator

from providers import is_video_only, requires_media

if TYPE_CHECKING:
    from apps.analytics.derive import DerivedMetric
    from apps.composer.models import PlatformPost, Post


def _serialize_utc_z(value: dt.datetime | None) -> str | None:
    """Render a datetime as ISO 8601 with a trailing ``Z`` for UTC.

    Pydantic's default datetime serialization emits ``+00:00`` for UTC,
    while Django's JSON encoder emits ``Z``. Without explicit normalization
    REST and MCP responses can disagree for the same instant.
    """
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=dt.UTC)
    return value.isoformat().replace("+00:00", "Z")


# ---------------------------------------------------------------------------
# /me
# ---------------------------------------------------------------------------


class AccountSummary(Schema):
    id: uuid.UUID
    platform: str
    account_name: str
    account_handle: str = ""
    connection_status: str
    char_limit: int = Field(
        2200,
        description="Maximum caption length the platform accepts. Reject locally before calling /posts.",
    )
    escaped_chars: str = Field(
        "",
        description=(
            "Characters the platform requires escaped, each costing two against ``char_limit``. "
            "LinkedIn escapes its reserved little-text set, so count a caption as "
            "``len(caption) + sum(caption.count(c) for c in escaped_chars)`` before rejecting it. "
            "Empty for platforms that publish the caption verbatim."
        ),
    )
    needs_title: bool = Field(
        False,
        description="True when the platform requires a title (YouTube, Pinterest). When false, the title field is ignored.",
    )
    supports_first_comment: bool = Field(
        True,
        description=(
            "True when the platform can auto-post a first comment after publish. "
            "False for TikTok, Pinterest, Bluesky, Google Business. "
            "LinkedIn Personal returns false when authorized via OIDC instead of the Community Management API. "
            "If false, ``first_comment`` is silently dropped at publish time."
        ),
    )
    requires_video: bool = Field(
        False,
        description=(
            "True when the platform publishes only video (TikTok, YouTube). Scheduling a post "
            "with no video in ``media_asset_ids`` is rejected with 422."
        ),
    )
    requires_media: bool = Field(
        False,
        description=(
            "True when the platform can't publish text alone (Instagram, Pinterest, and the "
            "``requires_video`` platforms). Scheduling a post with no ``media_asset_ids`` is "
            "rejected with 422."
        ),
    )

    @classmethod
    def from_social_account(cls, sa) -> AccountSummary:
        return cls(
            id=sa.id,
            platform=sa.platform,
            account_name=sa.account_name,
            account_handle=getattr(sa, "account_handle", "") or "",
            connection_status=sa.connection_status,
            char_limit=sa.char_limit,
            escaped_chars=sa.escaped_chars,
            needs_title=bool(sa.field_config.get("needs_title", False)),
            supports_first_comment=sa.supports_first_comment(),
            requires_video=is_video_only(sa.platform),
            requires_media=requires_media(sa.platform),
        )


class StorageSummary(Schema):
    used_bytes: int
    limit_bytes: int
    remaining_bytes: int
    plan_slug: str = Field("", description="IntelligenceSubscription plan slug; empty if no active subscription.")


class MeResponse(Schema):
    """Echoes everything the key is scoped to so an agent can self-introspect."""

    api_key_id: uuid.UUID
    workspace_id: uuid.UUID
    workspace_name: str
    organization_id: uuid.UUID
    permissions: list[str]
    storage: StorageSummary
    allowlisted_accounts: list[AccountSummary]


# ---------------------------------------------------------------------------
# /accounts
# ---------------------------------------------------------------------------


class AccountsListResponse(Schema):
    accounts: list[AccountSummary]


class InstagramAudioTrack(Schema):
    """One entry of Meta's ``/ig_audio``, passed through as Meta names it."""

    audio_id: str
    title: str | None = None
    display_artist: str | None = None
    duration_in_ms: int | None = None
    audio_type: str | None = None
    download_url: str | None = Field(None, description="Temporary (about 1.5 days); for listening, not for storing.")
    cover_artwork_thumbnail_uri: str | None = None
    ig_username: str | None = None
    on_platform_audio_preview_link: str | None = None


class InstagramAudioResponse(Schema):
    audio: list[InstagramAudioTrack]
    after: str | None = Field(None, description="Cursor for the next page; pass it back as ``after``.")


# ---------------------------------------------------------------------------
# /posts — write
# ---------------------------------------------------------------------------


PostAction = Literal["draft", "schedule"]


class InstagramReelOptions(Schema):
    """Music and cover for an Instagram Reel.

    Only for a post with exactly one video on an Instagram account connected
    through Facebook Login (``platform: instagram``); refused with 422 otherwise.
    Stored per channel in ``platform_extra["instagram"]``.
    """

    # A misspelt key would otherwise be dropped and the Reel go out without it.
    model_config = ConfigDict(extra="forbid")

    audio_id: str | None = Field(
        None,
        pattern=r"^[0-9]+$",
        max_length=64,
        description="Instagram library track, from ``GET /accounts/{id}/instagram/audio``.",
    )
    audio_volume: int | None = Field(None, ge=1, le=100, description="Music volume, 1-100 (Meta's default 100).")
    video_volume: int | None = Field(
        None, ge=1, le=100, description="Volume of the video's own sound under the music, 1-100 (Meta's default 100)."
    )
    thumb_offset: int | None = Field(
        None,
        ge=0,
        description="Cover frame, in milliseconds into the video. Meta ignores it when a cover image is set.",
    )
    cover_media_id: uuid.UUID | None = Field(
        None, description="A JPEG image in the workspace's media library to use as the Reel's cover."
    )

    @model_validator(mode="after")
    def _volumes_need_music(self) -> InstagramReelOptions:
        if (self.audio_volume or self.video_volume) and not self.audio_id:
            raise ValueError("audio_volume and video_volume need an audio_id.")
        return self


class PlatformOverride(Schema):
    """Per-account override of the post's title/caption/first_comment.

    Mirrors the three form fields the cookie-authenticated UI accepts
    (see [apps/composer/views.py:85-96]). Maps to the model's
    ``platform_specific_*`` columns on ``PlatformPost``.

    Each field is independent: omit a field (or send ``null``) to keep
    the post's default for that platform. Send a string (including ``""``
    to explicitly blank out the value just for this platform) to apply
    the override.
    """

    social_account_id: uuid.UUID = Field(
        ...,
        description="Must reference an account that is a child of this post.",
    )
    title: str | None = Field(None, max_length=255)
    caption: str | None = Field(None, max_length=10_000)
    first_comment: str | None = Field(None, max_length=10_000)


class CreatePostRequest(Schema):
    """Create a draft or directly schedule a post against one account.

    ``social_account_id`` MUST be in the key's allowlist; the auth class
    raises 403 otherwise.
    """

    social_account_id: uuid.UUID = Field(
        ...,
        description="ID of the SocialAccount to target. Must be in the key's allowlist.",
    )
    caption: str = Field(..., max_length=10_000)
    title: str = Field(
        "",
        max_length=255,
        description="Required on platforms where ``needs_title=true`` (YouTube, Pinterest). Ignored otherwise.",
    )
    first_comment: str = Field(
        "",
        max_length=10_000,
        description=(
            "Auto-posted as a reply ~120s after the main post lands. "
            "Silently dropped at publish time when the target account's "
            "``supports_first_comment`` is false (TikTok, Pinterest, "
            "Bluesky, Google Business; LinkedIn Personal in OIDC mode)."
        ),
    )
    internal_notes: str = Field(
        "",
        max_length=10_000,
        description=(
            "Private team-only note. Never published to any platform; surfaced only "
            "to your team via the API and the composer."
        ),
    )
    media_asset_ids: list[uuid.UUID] = Field(
        default_factory=list,
        description="MediaAsset IDs already uploaded to the workspace's media library. Position-ordered.",
    )
    platform_overrides: list[PlatformOverride] = Field(
        default_factory=list,
        description=(
            "Optional per-platform overrides of title / caption / first_comment. "
            "Each entry's social_account_id must equal the post's social_account_id "
            "in the current single-account API. Sending a field as ``null`` (or "
            "omitting it) leaves the post's default in place for that platform."
        ),
    )
    action: PostAction = Field(
        "draft",
        description=(
            "``draft`` parks the post for later editing/scheduling; "
            "``schedule`` requires ``scheduled_at`` and queues for publishing."
        ),
    )
    scheduled_at: dt.datetime | None = Field(
        None,
        description="UTC timestamp. Required when ``action='schedule'``.",
    )
    proposed_publish_at: dt.datetime | None = Field(
        None,
        description=(
            "Optional draft-stage suggested publish time (UTC), independent of "
            "``scheduled_at``. Stored as-is — not validated against the future and "
            "never queued for publishing; cleared automatically if the post is scheduled."
        ),
    )
    tags: list[str] = Field(
        default_factory=list,
        description=(
            "Free-form labels, e.g. ``P-0012`` or ``format:carousel``. Each at most 100 characters, "
            "at most 25 per post, duplicates dropped. New names are added to the workspace tag list."
        ),
    )
    category: str = Field(
        "",
        max_length=100,
        description=(
            "Name of one of the workspace's content categories (Settings → Categories). "
            "Empty for none. An unknown name is rejected with 422; categories are not created implicitly."
        ),
    )
    instagram: InstagramReelOptions | None = Field(
        None, description="Instagram Reels only: music from Instagram's library and a cover."
    )
    idempotency_key: str | None = Field(
        None,
        max_length=128,
        description="Optional client-chosen retry key. Same key + same body → replay first response.",
    )


class UpdatePostRequest(Schema):
    caption: str | None = Field(None, max_length=10_000)
    title: str | None = Field(None, max_length=255)
    first_comment: str | None = Field(None, max_length=10_000)
    internal_notes: str | None = Field(
        None,
        max_length=10_000,
        description="Private team-only note. Omit (or send null) to leave it unchanged.",
    )
    media_asset_ids: list[uuid.UUID] | None = None
    scheduled_at: dt.datetime | None = Field(
        None,
        description="If the post is currently scheduled, this re-times it. Ignored for drafts.",
    )
    proposed_publish_at: dt.datetime | None = Field(
        None,
        description="Set a draft's suggested publish time (UTC). Omit to leave it unchanged; send null to clear it.",
    )
    tags: list[str] | None = Field(
        None,
        description="Replaces the post's whole tag list. Omit (or send null) to leave it unchanged; ``[]`` clears it.",
    )
    category: str | None = Field(
        None,
        max_length=100,
        description='Content category name. Omit (or send null) to leave it unchanged; ``""`` clears it.',
    )
    instagram: InstagramReelOptions | None = Field(
        None,
        description=(
            "Instagram Reels only: replaces the stored music/cover as a whole. Omit (or send null) to leave it "
            "unchanged; ``{}`` clears it. Changing it on an approved post sends the post back to review."
        ),
    )


class ScheduleRequest(Schema):
    scheduled_at: dt.datetime = Field(..., description="UTC timestamp at which the publisher should fire the post.")
    approval_deadline: dt.datetime | None = Field(
        None,
        description=(
            "The post's approval deadline (UTC). When set, a post still pending review counts as approved because "
            "nobody approved it or sent it back by then; it is recorded as ``deadline_passed`` with the key's name "
            "and then scheduled. Refused (409) while the deadline is ahead, when any platform post is a draft, "
            "changes requested or rejected, and in the internal-and-client workflow."
        ),
    )


# ---------------------------------------------------------------------------
# /posts — read
# ---------------------------------------------------------------------------


class PlatformPostSummary(Schema):
    id: uuid.UUID
    social_account_id: uuid.UUID
    platform: str
    status: str
    scheduled_at: dt.datetime | None
    published_at: dt.datetime | None
    platform_post_id: str = ""
    publish_error: str = ""
    permalink: str | None = Field(
        None,
        description=(
            "Instagram only: the public URL of the published post (``https://www.instagram.com/p/<shortcode>/``), "
            "read back from Meta after publishing. ``null`` when not readable."
        ),
    )
    is_ai_generated: bool | None = Field(
        None,
        description=(
            "Instagram only: Meta's AI label on the published media, read back after publishing a post tagged "
            "``ki-generiert``. ``null`` when not asked for or not readable."
        ),
    )
    instagram: InstagramReelOptions | None = Field(None, description="Instagram Reels only: music and cover set.")
    media_audio_type: str | None = Field(
        None,
        description=(
            "Instagram only: ``MUSIC`` or ``ORIGINAL_SOUND`` as Meta reports it, read back after publishing "
            "a Reel with music. ``null`` when not asked for or not readable."
        ),
    )

    @field_serializer("scheduled_at", "published_at")
    def _serialize_dt(self, value: dt.datetime | None) -> str | None:
        return _serialize_utc_z(value)

    @classmethod
    def from_platform_post(cls, pp: PlatformPost) -> PlatformPostSummary:
        return cls(
            id=pp.id,
            social_account_id=pp.social_account_id,
            platform=pp.social_account.platform,
            status=pp.status,
            scheduled_at=pp.scheduled_at,
            published_at=pp.published_at,
            platform_post_id=pp.platform_post_id or "",
            publish_error=pp.publish_error or "",
            permalink=(pp.platform_extra or {}).get("permalink"),
            is_ai_generated=(pp.platform_extra or {}).get("is_ai_generated"),
            instagram=(pp.platform_extra or {}).get("instagram"),
            media_audio_type=(pp.platform_extra or {}).get("media_audio_type"),
        )


class ApprovalActionSummary(Schema):
    """One entry of a post's review history (newest first in ``PostResponse``)."""

    action: str = Field(
        ...,
        description=(
            "``submitted``, ``approved``, ``changes_requested``, ``rejected``, ``resubmitted``, ``held`` or "
            "``deadline_passed`` (nobody decided by the approval deadline, so it counts as approved)."
        ),
    )
    user_name: str = Field(
        "", description="Who acted: the API key's name for an agent, else the person. Empty if that user was deleted."
    )
    platform_post_id: uuid.UUID | None = Field(
        None, description="The platform child the decision targeted; null when it covered the whole post."
    )
    comment: str = ""
    created_at: dt.datetime

    @field_serializer("created_at")
    def _serialize_dt(self, value: dt.datetime | None) -> str | None:
        return _serialize_utc_z(value)

    @classmethod
    def from_action(cls, action) -> ApprovalActionSummary:
        return cls(
            action=action.action,
            user_name=action.actor_name,
            platform_post_id=action.platform_post_id,
            comment=action.comment,
            created_at=action.created_at,
        )


class PostResponse(Schema):
    id: uuid.UUID
    workspace_id: uuid.UUID
    title: str
    caption: str
    first_comment: str
    internal_notes: str
    scheduled_at: dt.datetime | None
    published_at: dt.datetime | None
    proposed_publish_at: dt.datetime | None
    status: str  # derived aggregate
    tags: list[str] = Field(default_factory=list)
    category: str | None = Field(None, description="Content category name, or null.")
    platform_posts: list[PlatformPostSummary]
    approval_history: list[ApprovalActionSummary] = Field(
        default_factory=list,
        description="Review decisions on this post, newest first: who submitted, approved or asked for changes, and when.",
    )
    created_at: dt.datetime
    updated_at: dt.datetime

    @field_serializer("scheduled_at", "published_at", "proposed_publish_at", "created_at", "updated_at")
    def _serialize_dt(self, value: dt.datetime | None) -> str | None:
        return _serialize_utc_z(value)

    @classmethod
    def from_post(cls, post: Post, *, include_internal_notes: bool = False) -> PostResponse:
        """Single source of truth for Post → API response shape.

        Used by both the REST router and MCP handlers so the two surfaces
        cannot drift. ``post.platform_posts`` should be prefetched with
        ``social_account`` to avoid an N+1.

        ``internal_notes`` is a team-only field. The composer hides it from
        ``client`` / ``viewer`` workspace roles, so the API/MCP mirror that by
        redacting it to ``""`` unless ``include_internal_notes`` is set. Call
        sites derive that flag from the caller's ``create_posts`` permission
        (see ``_can_view_internal_notes`` in the REST router and MCP handlers).
        It defaults to ``False`` so a new, unconverted call site fails closed —
        redacted — rather than leaking notes.
        """
        # ``.select_related()`` builds a *new* queryset, which discards any
        # prefetch cache and re-queries once per post — an N+1 on list views.
        # Use the cache when the caller prefetched, and fall back otherwise so
        # an un-prefetched single fetch still avoids a query per child.
        if "platform_posts" in getattr(post, "_prefetched_objects_cache", {}):
            children = post.platform_posts.all()
        else:
            children = post.platform_posts.select_related("social_account")
        platform_posts = [PlatformPostSummary.from_platform_post(pp) for pp in children]
        if "approval_actions" in getattr(post, "_prefetched_objects_cache", {}):
            actions = post.approval_actions.all()
        else:
            actions = post.approval_actions.select_related("user")
        return cls(
            id=post.id,
            workspace_id=post.workspace_id,
            title=post.title,
            caption=post.caption,
            first_comment=post.first_comment,
            internal_notes=post.internal_notes if include_internal_notes else "",
            scheduled_at=post.scheduled_at,
            published_at=post.published_at,
            proposed_publish_at=post.proposed_publish_at,
            status=post.status,
            tags=list(post.tags or []),
            category=post.category.name if post.category else None,
            platform_posts=platform_posts,
            approval_history=[ApprovalActionSummary.from_action(a) for a in actions],
            created_at=post.created_at,
            updated_at=post.updated_at,
        )


class PostsListResponse(Schema):
    posts: list[PostResponse]
    limit: int
    next_cursor: str | None = None


class PostCommentResponse(Schema):
    """A review comment on a post (the composer's comment thread)."""

    id: uuid.UUID
    post_id: uuid.UUID
    parent_id: uuid.UUID | None = Field(None, description="The comment this one replies to, if any.")
    author_name: str = Field(
        ..., description="The API key's name for comments written through the API, else the person's name."
    )
    body: str
    visibility: str = Field(..., description="``internal`` (team only) or ``external`` (also shown to clients).")
    created_at: dt.datetime

    @field_serializer("created_at")
    def _serialize_dt(self, value: dt.datetime | None) -> str | None:
        return _serialize_utc_z(value)

    @classmethod
    def from_comment(cls, comment) -> PostCommentResponse:
        return cls(
            id=comment.id,
            post_id=comment.post_id,
            parent_id=comment.parent_comment_id,
            author_name=comment.author_name,
            body=comment.body,
            visibility=comment.visibility,
            created_at=comment.created_at,
        )


class PostCommentsListResponse(Schema):
    comments: list[PostCommentResponse]


class CreatePostCommentRequest(Schema):
    body: str = Field(..., min_length=1, max_length=10_000)
    visibility: Literal["internal", "external"] = Field(
        "internal",
        description="``internal`` (default) stays within the team; ``external`` is also shown to client reviewers.",
    )
    parent_id: uuid.UUID | None = Field(None, description="Reply to this comment of the same post.")


# ---------------------------------------------------------------------------
# /ideas — the Ideas board
# ---------------------------------------------------------------------------


class IdeaRequest(Schema):
    """Fields of an idea card. On PATCH, omitted (or null) fields stay unchanged."""

    title: str | None = Field(None, max_length=255)
    description: str | None = Field(None, max_length=20_000, description="Card body (plain text).")
    tags: list[str] | None = Field(
        None,
        description="Replaces the card's tag list. At most 25 tags of up to 100 characters; new names join the workspace tag list.",
    )
    group_id: uuid.UUID | None = Field(
        None, description="Board column (see ``GET /ideas/groups``). New cards default to the first column."
    )
    media_asset_ids: list[uuid.UUID] | None = Field(
        None, description="Replaces the attachments, in order; the first is the card's cover. ``[]`` removes all."
    )
    post_id: uuid.UUID | None = Field(
        None,
        description="Link the post made from this idea (one post per idea). The post must be visible to the key.",
    )


class CreateIdeaRequest(IdeaRequest):
    title: str = Field(..., min_length=1, max_length=255)


class IdeaResponse(Schema):
    id: uuid.UUID
    workspace_id: uuid.UUID
    title: str
    description: str
    tags: list[str]
    group_id: uuid.UUID | None
    group_name: str = ""
    position: int
    media_asset_ids: list[uuid.UUID]
    post_id: uuid.UUID | None = Field(None, description="The post this idea was turned into, if any.")
    created_at: dt.datetime
    updated_at: dt.datetime

    @field_serializer("created_at", "updated_at")
    def _serialize_dt(self, value: dt.datetime | None) -> str | None:
        return _serialize_utc_z(value)

    @classmethod
    def from_idea(cls, idea) -> IdeaResponse:
        return cls(
            id=idea.id,
            workspace_id=idea.workspace_id,
            title=idea.title,
            description=idea.description,
            tags=list(idea.tags or []),
            group_id=idea.group_id,
            group_name=idea.group.name if idea.group_id else "",
            position=idea.position,
            media_asset_ids=[m.media_asset_id for m in idea.media_attachments.all()],
            post_id=idea.post_id,
            created_at=idea.created_at,
            updated_at=idea.updated_at,
        )


class IdeasListResponse(Schema):
    ideas: list[IdeaResponse]
    limit: int
    next_cursor: str | None = None


class IdeaGroupRequest(Schema):
    name: str | None = Field(None, max_length=100)
    position: int | None = Field(None, ge=0, description="Column order, left to right (0 first).")


class CreateIdeaGroupRequest(IdeaGroupRequest):
    name: str = Field(..., min_length=1, max_length=100)


class IdeaGroupResponse(Schema):
    id: uuid.UUID
    name: str
    position: int

    @classmethod
    def from_group(cls, group) -> IdeaGroupResponse:
        return cls(id=group.id, name=group.name, position=group.position)


class IdeaGroupsListResponse(Schema):
    groups: list[IdeaGroupResponse]


# ---------------------------------------------------------------------------
# /calendar/events — custom calendar events
# ---------------------------------------------------------------------------


class CalendarEventRequest(Schema):
    """An all-day event bar on the calendar. On PATCH, omitted (or null) fields stay unchanged."""

    title: str | None = Field(None, max_length=200)
    description: str | None = Field(None, max_length=10_000)
    start_date: dt.date | None = Field(None, description="First day (YYYY-MM-DD).")
    end_date: dt.date | None = Field(None, description="Last day, inclusive. Defaults to start_date on create.")
    color: str | None = Field(None, description="Hex colour of the bar, e.g. ``#3B82F6`` (the default).")


class CreateCalendarEventRequest(CalendarEventRequest):
    title: str = Field(..., min_length=1, max_length=200)
    start_date: dt.date = Field(..., description="First day (YYYY-MM-DD).")


class CalendarEventResponse(Schema):
    id: uuid.UUID
    workspace_id: uuid.UUID
    title: str
    description: str
    start_date: dt.date
    end_date: dt.date
    color: str
    created_at: dt.datetime
    updated_at: dt.datetime

    @field_serializer("created_at", "updated_at")
    def _serialize_dt(self, value: dt.datetime | None) -> str | None:
        return _serialize_utc_z(value)

    @classmethod
    def from_event(cls, event) -> CalendarEventResponse:
        return cls(
            id=event.id,
            workspace_id=event.workspace_id,
            title=event.title,
            description=event.description,
            start_date=event.start_date,
            end_date=event.end_date,
            color=event.color,
            created_at=event.created_at,
            updated_at=event.updated_at,
        )


class CalendarEventsListResponse(Schema):
    events: list[CalendarEventResponse]


# ---------------------------------------------------------------------------
# /media — write + read
# ---------------------------------------------------------------------------


class MediaAssetResponse(Schema):
    """Single MediaAsset as exposed to the API.

    ``url`` is whatever ``MediaAsset.file.url`` resolves to — a presigned
    URL with a configurable TTL on S3/R2, or a local ``/media/...`` path
    on local storage. Agents should treat it as short-lived and always
    reference the asset by ``id`` in subsequent calls.

    ``last_used_at`` is the max ``created_at`` across every Post that
    references this asset via ``PostMedia``. It is populated only on
    list/detail responses, never on the upload 201.
    """

    id: uuid.UUID
    # ``organization`` is a nullable FK on ``MediaAsset`` (see
    # [apps/media_library/models.py:93-99]). Pre-migration legacy rows can
    # exist with org=NULL, and Pydantic rejects them at response time if
    # this isn't optional. Staging hit this on 2026-06-01 with the agent
    # API media list endpoint.
    organization_id: uuid.UUID | None
    workspace_id: uuid.UUID | None
    filename: str
    media_type: str
    mime_type: str
    file_size: int
    file_size_display: str
    width: int
    height: int
    aspect_ratio: float
    duration: float
    title: str
    alt_text: str
    tags: list[str]
    folder_id: uuid.UUID | None
    is_starred: bool
    is_shared: bool
    processing_status: str
    url: str
    thumbnail_url: str | None
    last_used_at: dt.datetime | None = None
    created_at: dt.datetime
    updated_at: dt.datetime

    @field_serializer("last_used_at", "created_at", "updated_at")
    def _serialize_dt(self, value: dt.datetime | None) -> str | None:
        return _serialize_utc_z(value)

    @classmethod
    def from_asset(cls, asset, *, last_used_at: dt.datetime | None = None) -> MediaAssetResponse:
        return cls(
            id=asset.id,
            organization_id=asset.organization_id,
            workspace_id=asset.workspace_id,
            filename=asset.filename,
            media_type=asset.media_type,
            mime_type=asset.mime_type or "",
            file_size=int(asset.file_size or 0),
            file_size_display=asset.file_size_display,
            width=int(asset.width or 0),
            height=int(asset.height or 0),
            aspect_ratio=float(asset.aspect_ratio or 0),
            duration=float(asset.duration or 0),
            title=asset.title or "",
            alt_text=asset.alt_text or "",
            tags=list(asset.tags or []),
            folder_id=asset.folder_id,
            is_starred=bool(asset.is_starred),
            is_shared=bool(asset.is_shared),
            processing_status=asset.processing_status,
            url=_safe_file_url(asset.file),
            thumbnail_url=_safe_file_url(asset.thumbnail) or None,
            last_used_at=last_used_at,
            created_at=asset.created_at,
            updated_at=asset.updated_at,
        )


def _safe_file_url(file_field) -> str:
    """Return ``file_field.url`` if the field is set, else ``""``.

    ``FileField.url`` raises ``ValueError`` when the field is blank, which
    happens for ``thumbnail`` on every asset before async processing
    finishes.
    """
    if not file_field:
        return ""
    try:
        return file_field.url or ""
    except (ValueError, AttributeError):
        return ""


class MediaAssetListResponse(Schema):
    items: list[MediaAssetResponse]
    next_cursor: str | None = None
    limit: int


# ---------------------------------------------------------------------------
# /analytics — read
# ---------------------------------------------------------------------------


class DerivedMetricResponse(Schema):
    """A single derived metric over a rolling window.

    Mirrors ``apps.analytics.derive.DerivedMetric`` but with a stable wire
    shape: agents can rely on every metric carrying the same fields.
    The dataclass itself isn't a Pydantic model, so we route through
    :meth:`from_derived` rather than letting Ninja convert it implicitly.
    """

    key: str = Field(..., description="Metric identifier (e.g. ``views``, ``likes``, ``engagement``).")
    label: str = Field(..., description="Human-readable label for the metric (e.g. ``Views``).")
    kind: str = Field(..., description="Format hint: ``count`` | ``percent`` | ``minutes``.")
    value: float = Field(
        ...,
        description=(
            "Aggregate value over the current window. Sum for ``count`` metrics, "
            "YouTube uses the native whole-period report for every metric, including watch-time totals "
            "and averageViewPercentage. Other platforms may average daily percent/minute values."
        ),
    )
    delta: float = Field(
        ...,
        description=(
            "Percent change vs. the previous equal-length window, calculated by BrightBean. "
            "``0.0`` when there is no prior baseline."
        ),
    )
    series: list[float | None] = Field(
        default_factory=list,
        description=(
            "Daily values for the current window, oldest first. ``null`` for a day the platform "
            "hasn't reported yet (for example YouTube Analytics' 2-3 day lag), which is not a zero."
        ),
    )
    calculated_by_brightbean: bool = Field(
        False,
        description=(
            "``true`` when BrightBean calculated ``value`` rather than the platform reporting it: the "
            "engagement rate, daily averages, and estimates on supported platforms. "
            "Disclosure does not permit prohibited derived metrics. YouTube values are native reports."
        ),
    )
    averaged: bool = Field(False, description="``value`` is BrightBean's average of the platform's daily figures.")
    estimated: bool = Field(
        False,
        description=(
            "``value`` was estimated by BrightBean from other counts — summed per-post deltas when the "
            "platform's account-level analytics weren't available or were older, or differences between "
            "follower totals."
        ),
    )
    comparison_available: bool = Field(True, description="Whether delta has a complete, nonzero comparison baseline.")

    @classmethod
    def from_derived(
        cls, key: str, label: str, derived: DerivedMetric, *, calculated: bool = False
    ) -> DerivedMetricResponse:
        """``calculated`` marks a value BrightBean always computes (the
        engagement rate), on top of what ``derived`` records about itself."""
        return cls(
            key=key,
            label=label,
            kind=derived.kind,
            value=derived.value,
            delta=derived.delta,
            series=list(derived.series),
            calculated_by_brightbean=calculated or derived.averaged or derived.estimated,
            averaged=derived.averaged,
            estimated=derived.estimated,
            comparison_available=derived.comparison_available,
        )


class EngagementCardResponse(Schema):
    rate: DerivedMetricResponse = Field(
        ...,
        description=(
            "Engagement rate = sum(parts) / denom * 100, calculated by BrightBean. The denom is the "
            "first of ``views, reach, impressions, plays`` with data, falling back to the follower count."
        ),
    )
    parts: list[DerivedMetricResponse] = Field(
        default_factory=list,
        description="The component metrics that feed the rate's numerator (likes, comments, shares, …).",
    )
    formula: str | None = Field(
        None,
        description=(
            "How the rate was calculated, e.g. ``(Likes + Comments + Shares) ÷ Views``. "
            "``null`` when there was nothing to divide by yet."
        ),
    )


class ReportingPeriodResponse(Schema):
    start: dt.date
    end: dt.date
    timezone: str
    latest_reported_day: dt.date | None = None


class AccountAnalyticsResponse(Schema):
    """Channel-level analytics summary over a rolling window of days."""

    account_id: uuid.UUID
    platform: str
    account_name: str
    connection_status: str = Field(
        ...,
        description=(
            "``connected``, ``token_expiring``, ``disconnected``, or ``error``. "
            "Disconnected accounts still return historical analytics, but new data may not be flowing."
        ),
    )
    days: int = Field(..., description="Window size (in days) used for derivation. One of 7, 30, or 90.")
    reporting_period: ReportingPeriodResponse | None = None
    analytics_available: bool = Field(
        ...,
        description=(
            "``false`` for platforms whose APIs don't expose aggregate analytics "
            "(currently LinkedIn Personal, Bluesky, Mastodon). Metric arrays are empty when false."
        ),
    )
    unavailable_reason: str | None = Field(
        None,
        description="Human-readable reason the analytics surface is unavailable, when ``analytics_available`` is false.",
    )
    hero_metrics: list[DerivedMetricResponse] = Field(
        default_factory=list,
        description="Top-line per-channel KPIs. YouTube includes separate likes, comments and shares here.",
    )
    engagement: EngagementCardResponse | None = Field(
        None,
        description="Engagement-rate card, or ``null`` when the platform lacks a reach-like denominator.",
    )
    follower_growth: DerivedMetricResponse | None = Field(
        None,
        description="New followers / subscribers gained over the window, when the platform reports it.",
    )
    captured_at: dt.datetime | None = Field(
        None,
        description="Most recent ``captured_at`` across the account's snapshots. ``null`` if no rows yet.",
    )
    next_sync_eta: dt.datetime | None = Field(
        None,
        description=(
            "Approximate next time the background sync will refresh this account. "
            "``null`` for platforms without analytics. Use it to pick a polling delay."
        ),
    )

    @field_serializer("captured_at", "next_sync_eta")
    def _serialize_dt(self, value: dt.datetime | None) -> str | None:
        return _serialize_utc_z(value)


class PostMetricTileResponse(Schema):
    """One metric tile in the per-post analytics drawer."""

    key: str
    label: str
    kind: str
    value: float = Field(..., description="Most recent snapshot value for this metric on this post.")
    series: list[float] = Field(
        default_factory=list,
        description="Daily sparkline since publish — one entry per day with a recorded snapshot.",
    )
    is_primary: bool = Field(
        False,
        description="True for the platform's default headline metric (e.g. ``views`` for YouTube).",
    )


class PlatformPostAnalyticsResponse(Schema):
    """Analytics for a single per-platform child of a Post."""

    platform_post_id: uuid.UUID
    social_account_id: uuid.UUID
    platform: str
    status: str
    published_at: dt.datetime | None
    analytics_available: bool = Field(
        ...,
        description=(
            "``false`` for platforms without analytics. ``true`` for everything else — including "
            "drafts and scheduled posts, which simply return empty metric tiles until publish."
        ),
    )
    unavailable_reason: str | None = None
    metric_tiles: list[PostMetricTileResponse] = Field(
        default_factory=list,
        description="One tile per metric this platform reports. Empty until the first snapshot lands.",
    )
    captured_at: dt.datetime | None = Field(
        None,
        description="Most recent ``captured_at`` across this platform-post's snapshots.",
    )
    next_sync_eta: dt.datetime | None = Field(
        None,
        description=(
            "Approximate next sync time based on the post's age: <24h→+1h, 1-7d→+6h, 7-30d→+1d, "
            "30-90d→+7d, >90d→null (syncs have stopped)."
        ),
    )

    @field_serializer("published_at", "captured_at", "next_sync_eta")
    def _serialize_dt(self, value: dt.datetime | None) -> str | None:
        return _serialize_utc_z(value)


class PostAnalyticsResponse(Schema):
    """Analytics for a Post, with per-platform breakdown.

    Mirrors ``PostResponse``'s parent-Post-with-platform-children shape so
    agents that already track ``post_id`` from ``schedule_post`` /
    ``create_draft`` can poll analytics without learning new IDs.
    """

    post_id: uuid.UUID
    workspace_id: uuid.UUID
    title: str
    caption: str
    platform_posts: list[PlatformPostAnalyticsResponse]


# ---------------------------------------------------------------------------
# /inbox — read + reply drafting
# ---------------------------------------------------------------------------


class InboxReplyResponse(Schema):
    """One outbound reply to an inbox message.

    A reply is created as ``draft``, then a send step delivers it to the
    platform and moves it to ``sent`` (or ``failed`` with a human-readable
    ``send_error`` if the platform refused it). ``sent_at`` /
    ``platform_reply_id`` are populated only once ``status == "sent"``.
    """

    id: uuid.UUID
    inbox_message_id: uuid.UUID
    status: str
    body: str
    author_email: str = ""
    platform_reply_id: str = ""
    send_error: str = ""
    created_at: dt.datetime
    updated_at: dt.datetime
    sent_at: dt.datetime | None = None

    @field_serializer("created_at", "updated_at", "sent_at")
    def _serialize_dt(self, value: dt.datetime | None) -> str | None:
        return _serialize_utc_z(value)

    @classmethod
    def from_reply(cls, reply) -> InboxReplyResponse:
        author = getattr(reply, "author", None)
        return cls(
            id=reply.id,
            inbox_message_id=reply.inbox_message_id,
            status=reply.status,
            body=reply.body,
            author_email=(getattr(author, "email", "") or ""),
            platform_reply_id=reply.platform_reply_id or "",
            send_error=reply.send_error or "",
            created_at=reply.created_at,
            updated_at=reply.updated_at,
            sent_at=reply.sent_at,
        )


class InboxAttachmentResponse(Schema):
    type: str
    url: str = ""


class InboxReplyEligibilityResponse(Schema):
    can_send: bool
    reason: str = ""
    window: str
    standard_reply_until: dt.datetime | None = None
    human_reply_until: dt.datetime | None = None
    human_agent: bool = False

    @field_serializer("standard_reply_until", "human_reply_until")
    def _serialize_deadline(self, value):
        return _serialize_utc_z(value)


class InboxMessageResponse(Schema):
    """An inbound comment / mention / DM / review in the unified inbox."""

    id: uuid.UUID
    workspace_id: uuid.UUID
    social_account_id: uuid.UUID
    platform: str
    message_type: str
    status: str
    sentiment: str
    sender_name: str
    sender_handle: str = ""
    body: str
    related_post_id: uuid.UUID | None = None
    received_at: dt.datetime
    created_at: dt.datetime
    replies: list[InboxReplyResponse] = Field(default_factory=list)
    attachments: list[InboxAttachmentResponse] = Field(default_factory=list)
    reply_eligibility: InboxReplyEligibilityResponse = Field(
        description="Platform and reply-window eligibility for REST/MCP. Sending also requires reply_from_inbox permission."
    )

    @field_serializer("received_at", "created_at")
    def _serialize_dt(self, value: dt.datetime | None) -> str | None:
        return _serialize_utc_z(value)

    @classmethod
    def from_message(cls, message, *, include_replies: bool = False) -> InboxMessageResponse:
        from apps.inbox.reply_policy import reply_eligibility

        replies: list[InboxReplyResponse] = []
        if include_replies:
            if "replies" in getattr(message, "_prefetched_objects_cache", {}):
                rows = message.replies.all()
            else:
                rows = message.replies.select_related("author")
            replies = [InboxReplyResponse.from_reply(r) for r in rows]
        return cls(
            id=message.id,
            workspace_id=message.workspace_id,
            social_account_id=message.social_account_id,
            platform=message.social_account.platform,
            message_type=message.message_type,
            status=message.status,
            sentiment=message.sentiment,
            sender_name=message.sender_name,
            sender_handle=message.sender_handle or "",
            body=message.body or "",
            related_post_id=message.related_post_id,
            received_at=message.received_at,
            created_at=message.created_at,
            replies=replies,
            attachments=message.attachments,
            reply_eligibility=reply_eligibility(message),
        )


class InboxMessagesListResponse(Schema):
    messages: list[InboxMessageResponse]
    limit: int
    next_cursor: str | None = None


class CreateReplyRequest(Schema):
    body: str = Field(..., min_length=1, max_length=10_000, description="The reply text.")
    idempotency_key: str | None = Field(
        None,
        max_length=128,
        description="Optional client-chosen retry key. Same key + same body → replay first response.",
    )
    send: bool = Field(
        False,
        description=(
            "When true, immediately deliver the reply to the platform instead of "
            "leaving it as a draft. Requires the ``reply_from_inbox`` permission."
        ),
    )


class UpdateReplyRequest(Schema):
    body: str = Field(..., min_length=1, max_length=10_000, description="Replacement reply text.")


# ---------------------------------------------------------------------------
# Error envelope (used by the exception handler in api.py)
# ---------------------------------------------------------------------------


class ErrorResponse(Schema):
    error: str
    detail: str | None = None
    tier: str | None = None
    limit: int | None = None
    remaining: int | None = None
    retry_after: int | None = None
    reset_at: dt.datetime | None = None
