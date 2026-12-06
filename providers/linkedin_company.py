"""LinkedIn provider variant for Company Page posting.

Lists organizations the authenticated member administers, lets the user
pick one, and publishes to that Company Page via the organization URN.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from urllib.parse import quote

from .exceptions import APIError
from .linkedin import API_BASE, LINKEDIN_HEADERS, LinkedInProvider, _encode_urn
from .types import AccountMetrics, AccountProfile, PostMetrics

logger = logging.getLogger(__name__)


class LinkedInCompanyProvider(LinkedInProvider):
    """LinkedIn provider scoped to Company Page posting."""

    @property
    def platform_name(self) -> str:
        return "LinkedIn (Company Page)"

    @property
    def required_scopes(self) -> list[str]:
        return [
            "r_basicprofile",
            "w_member_social",
            "w_organization_social",
            "r_organization_social",
            "rw_organization_admin",
            # Commenting as the page: without it LinkedIn answers
            # 403 partnerApiSocialActions.CREATE on the first comment.
            "w_organization_social_feed",
        ]

    # ------------------------------------------------------------------
    # Analytics (organizationalEntityShareStatistics, needs rw_organization_admin)
    # ------------------------------------------------------------------

    def _org_urn(self) -> str:
        """The page's organization URN; the analytics sync passes its id as ``organization_id``."""
        org_id = self.credentials.get("organization_id")
        if not org_id:
            raise ValueError("LinkedIn Company Page analytics need the organization_id credential")
        return f"urn:li:organization:{org_id}"

    def _share_statistics(self, access_token: str, extra_query: str) -> list[dict]:
        # Built by hand: Rest.li 2.0 wants List(...) and (...) literal and only the URNs
        # percent-encoded, which httpx's params encoding would not keep.
        query = f"q=organizationalEntity&organizationalEntity={quote(self._org_urn(), safe='')}&{extra_query}"
        resp = self._request(
            "GET",
            f"{API_BASE}/rest/organizationalEntityShareStatistics?{query}",
            access_token=access_token,
            headers=LINKEDIN_HEADERS,
        )
        return resp.json().get("elements", [])

    def get_post_metrics(self, access_token: str, post_id: str) -> PostMetrics:
        """Lifetime statistics of one page post.

        LinkedIn wants the organization and the post in its own parameter:
        ``shares=List(urn)`` for ``urn:li:share``, ``ugcPosts=List(urn)`` for
        ``urn:li:ugcPost``. The ``ugcPosts[0]=`` form in LinkedIn's docs is
        refused with QUERY_PARAM_NOT_ALLOWED under Rest.li 2.0 (seen 2026-12-06).
        A post missing from ``elements`` had no activity yet.
        """
        encoded = quote(post_id, safe="")
        param = "ugcPosts" if post_id.startswith("urn:li:ugcPost:") else "shares"
        extra_query = f"{param}=List({encoded})"
        elements = self._share_statistics(access_token, extra_query)
        if not elements:
            return PostMetrics(extra={"raw_statistics": {}})
        stats = elements[0].get("totalShareStatistics", {})
        return PostMetrics(
            impressions=stats.get("impressionCount", 0),
            engagements=stats.get("engagementCount", 0),
            likes=stats.get("likeCount", 0),
            comments=stats.get("commentCount", 0),
            shares=stats.get("shareCount", 0),
            clicks=stats.get("clickCount", 0),
            extra={"raw_statistics": stats},
        )

    def get_account_metrics(self, access_token: str, date_range: tuple[datetime, datetime]) -> AccountMetrics:
        """Organic impressions of all page posts in ``date_range``, from LinkedIn's daily statistics.

        The sync asks one day at a time (start 00:00, end 23:59:59.999); LinkedIn's
        end is exclusive, so it is rounded up to the next whole second. Only the
        last 12 months are available. ``followers`` is the page's current total.
        """
        start, end = date_range
        start_ms = int(start.timestamp() * 1000)
        end_ms = int((end.replace(microsecond=0) + timedelta(seconds=1)).timestamp() * 1000)
        elements = self._share_statistics(
            access_token,
            f"timeIntervals=(timeRange:(start:{start_ms},end:{end_ms}),timeGranularityType:DAY)",
        )
        totals = [e.get("totalShareStatistics", {}) for e in elements]
        return AccountMetrics(
            followers=self._follower_total(access_token),
            impressions=sum(t.get("impressionCount", 0) for t in totals),
            extra={"raw_statistics": totals},
        )

    def _follower_total(self, access_token: str) -> int | None:
        """The page's current follower count (``networkSizes``), or ``None`` if LinkedIn refuses.

        A live total, not a daily figure: the sync stores it on the day it runs. Daily
        follower gains exist too, but LinkedIn only reports them up to two days back and
        the sync never revisits a day it has stored. ``None`` keeps a failed fetch from
        costing the day's impressions.
        """
        try:
            resp = self._request(
                "GET",
                f"{API_BASE}/rest/networkSizes/{_encode_urn(self._org_urn())}?edgeType=COMPANY_FOLLOWED_BY_MEMBER",
                access_token=access_token,
                headers=LINKEDIN_HEADERS,
            )
        except APIError as exc:
            logger.warning("LinkedIn follower count failed: %s", exc)
            return None
        size = resp.json().get("firstDegreeSize")
        return int(size) if size is not None else None

    def _comment_actor(self, access_token: str, post_id: str) -> str:
        """Comment as the page that authored the post, not as the admin who connected it.

        ``publish_comment`` gets no account, so the post's own author is the
        reliable source for the organization URN (one GET, covered by
        r_organization_social).
        """
        resp = self._request(
            "GET",
            f"{API_BASE}/rest/posts/{_encode_urn(post_id)}",
            access_token=access_token,
            headers=LINKEDIN_HEADERS,
        )
        author = resp.json().get("author", "")
        if author.startswith("urn:li:organization:"):
            return author
        return super()._comment_actor(access_token, post_id)

    def get_profile(self, access_token: str, *, organization_id: str | None = None) -> AccountProfile:
        """The page's name and logo when ``organization_id`` is given, else the connected member.

        Inbox, replies and the comment fallback still need the member, so the
        member stays the default. ``/v2/me`` would give the member's name and
        their photo as a bare ``digitalmediaAsset`` URN, not a URL.
        """
        if not organization_id:
            return super().get_profile(access_token)
        page = next((p for p in self.get_user_pages(access_token) if p["id"] == organization_id), None)
        if page is None:
            # Empty fields: the health check keeps the stored name and logo.
            logger.warning("LinkedIn organization %s is not among the member's administered pages", organization_id)
            return AccountProfile(platform_id=organization_id, name="")
        return AccountProfile(
            platform_id=organization_id,
            name=page["name"],
            handle=page["handle"] or None,
            avatar_url=page["picture"],
        )

    def get_user_pages(self, access_token: str) -> list[dict]:
        resp = self._request(
            "GET",
            f"{API_BASE}/v2/organizationalEntityAcls"
            "?q=roleAssignee&role=ADMINISTRATOR"
            "&projection=(elements*(organizationalTarget~(id,localizedName,vanityName,logoV2(original~:playableStreams))))",
            access_token=access_token,
            headers=LINKEDIN_HEADERS,
        )
        data = resp.json()
        pages: list[dict] = []
        for element in data.get("elements", []):
            org = element.get("organizationalTarget~", {})
            org_urn = element.get("organizationalTarget", "")
            org_id = org_urn.split(":")[-1] if org_urn else org.get("id", "")
            logo_url = None
            logo = org.get("logoV2", {}).get("original~", {})
            elements = logo.get("elements", [])
            if elements:
                identifiers = elements[0].get("identifiers", [])
                if identifiers:
                    logo_url = identifiers[0].get("identifier")
            pages.append(
                {
                    "id": str(org_id),
                    "name": org.get("localizedName", ""),
                    "handle": org.get("vanityName", ""),
                    "access_token": access_token,
                    "picture": logo_url,
                }
            )
        return pages
