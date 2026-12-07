"""Preventive care checklist from MyHealthfinder (U.S. Office of Disease Prevention and
Health Promotion, HHS).

    GET https://odphp.health.gov/myhealthfinder/api/v4/myhealthfinder.json
        ?age=&sex=female|male&pregnant=0|1&sexuallyActive=0|1&tobaccoUse=0|1

- Free, no key. Recommendations come from the USPSTF, CDC's ACIP, and HRSA. (API versions
  2 and 3 were retired in August 2026.)
- Terms of use: show the MyHealthfinder logo and a link to MyHealthfinder with the content,
  and don't alter it. So titles and categories are shown as returned (only trimmed), each
  item links to its accessible page on health.gov, and nothing is reworded by a model.
- Answers are cached for 24 h per input combination (they change rarely), at most 256
  combinations. The query carries age and sex, so request URLs are never logged (the httpx
  logger stays at WARNING, invariant 16).
- The patient's inputs and the items they ticked live in
  ("patients", user_id, "preventive") key "checklist":
  {profile: {age, sex, pregnant, sexually_active, tobacco_use}, done: {item_id: {on, note}}}
"""

from __future__ import annotations

import html
import logging
import re
import time
from collections import OrderedDict
from datetime import UTC, datetime
from typing import Any, Literal

import httpx
from langgraph.store.base import BaseStore
from pydantic import BaseModel, Field

log = logging.getLogger(__name__)

ENDPOINT = "https://odphp.health.gov/myhealthfinder/api/v4/myhealthfinder.json"
HOME = "https://odphp.health.gov/myhealthfinder"
LOGO = "https://odphp.health.gov/themes/custom/healthfinder/images/MyHF.svg"
ALLOWED_URL_PREFIX = "https://odphp.health.gov/"
CACHE_TTL_S = 24 * 3600
CACHE_MAX = 256
ATTRIBUTION = (
    "Source: MyHealthfinder, U.S. Department of Health and Human Services (" + HOME + "). "
    "Recommendations from the USPSTF, CDC (ACIP), and HRSA."
)

_cache: OrderedDict[tuple[Any, ...], tuple[float, dict[str, Any]]] = OrderedDict()
_client: httpx.AsyncClient | None = None


class PreventiveProfile(BaseModel):
    age: int = Field(ge=1, le=120)
    sex: Literal["female", "male"]
    pregnant: bool = False
    sexually_active: bool = False
    tobacco_use: bool = False


class PreventiveError(Exception):
    """MyHealthfinder couldn't be reached or answered with an error."""


def preventive_ns(user_id: str) -> tuple[str, ...]:
    return ("patients", user_id, "preventive")


def set_http_client(client: httpx.AsyncClient | None) -> None:
    global _client
    _client = client


def reset_state() -> None:
    _cache.clear()


async def aclose() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None


def _http() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(
            timeout=httpx.Timeout(10.0, connect=5.0),
            headers={"User-Agent": "multi-agent-inquiry/0.1 (preventive-care lookup)"},
        )
    return _client


def _plain(fragment: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", fragment or "")).split())


def parse(data: dict[str, Any]) -> dict[str, Any]:
    result = data.get("Result") or {}
    if str(result.get("Error", "False")).lower() not in ("false", "0", ""):
        raise PreventiveError("api_error")
    resources = ((result.get("Resources") or {}).get("All") or {}).get("Resource") or []
    items, categories = [], {}
    for r in resources:
        url = str(r.get("AccessibleVersion") or "")
        if not url.startswith(ALLOWED_URL_PREFIX):
            url = HOME
        category = str(r.get("MyHFCategory") or "Other").strip()
        categories.setdefault(category, _plain(str(r.get("MyHFCategoryHeading") or "")))
        items.append(
            {
                "id": str(r.get("Id") or ""),
                "title": str(r.get("MyHFTitle") or r.get("Title") or "").strip(),
                "page_title": str(r.get("Title") or "").strip(),
                "category": category,
                "url": url,
            }
        )
    logo = next(
        (
            str(r["HealthfinderLogo"])
            for r in resources
            if str(r.get("HealthfinderLogo", "")).startswith(ALLOWED_URL_PREFIX)
        ),
        LOGO,
    )
    return {
        "heading": _plain(str(result.get("MyHFHeading") or "")),
        "about": _plain(str(result.get("AboutTheseResults") or "")),
        "categories": [{"name": k, "heading": v} for k, v in categories.items()],
        "items": [i for i in items if i["id"] and i["title"]],
        "logo": logo,
        "home": HOME,
        "attribution": ATTRIBUTION,
    }


async def recommendations(p: PreventiveProfile) -> dict[str, Any]:
    key = (p.age, p.sex, p.pregnant, p.sexually_active, p.tobacco_use)
    now = time.monotonic()
    hit = _cache.get(key)
    if hit and hit[0] > now:
        _cache.move_to_end(key)
        return hit[1]
    params = {
        "age": p.age,
        "sex": p.sex,
        "pregnant": int(p.pregnant and p.sex == "female"),
        "sexuallyActive": int(p.sexually_active),
        "tobaccoUse": int(p.tobacco_use),
    }
    try:
        resp = await _http().get(ENDPOINT, params=params)
        resp.raise_for_status()
        out = parse(resp.json())
    except (httpx.HTTPError, ValueError) as e:
        log.warning("myhealthfinder failed: %s", type(e).__name__)
        raise PreventiveError(type(e).__name__) from None
    _cache[key] = (now + CACHE_TTL_S, out)
    while len(_cache) > CACHE_MAX:
        _cache.popitem(last=False)
    return out


# --- the patient's checklist -----------------------------------------------------------


async def get_checklist(store: BaseStore, user_id: str) -> dict[str, Any]:
    item = await store.aget(preventive_ns(user_id), "checklist")
    value = dict(item.value) if item else {}
    return {"profile": value.get("profile"), "done": dict(value.get("done") or {})}


async def save_profile(store: BaseStore, user_id: str, profile: PreventiveProfile) -> None:
    current = await get_checklist(store, user_id)
    await store.aput(
        preventive_ns(user_id),
        "checklist",
        {"profile": profile.model_dump(), "done": current["done"]},
        index=False,
    )


async def mark(
    store: BaseStore, user_id: str, item_id: str, done: bool, on: str = "", note: str = ""
) -> dict[str, Any]:
    current = await get_checklist(store, user_id)
    if done:
        current["done"][item_id] = {
            "on": on or datetime.now(UTC).date().isoformat(),
            "note": note,
        }
    else:
        current["done"].pop(item_id, None)
    await store.aput(preventive_ns(user_id), "checklist", current, index=False)
    return current


def render_checklist(rec: dict[str, Any], done: dict[str, Any]) -> str:
    """Titles exactly as MyHealthfinder returns them, grouped by its categories, with the
    patient's own ticks. The link is the item's page on health.gov."""
    lines = [rec["heading"]] if rec.get("heading") else []
    for cat in rec["categories"]:
        lines.append(f"{cat['name']}:")
        for i in rec["items"]:
            if i["category"] != cat["name"]:
                continue
            tick = done.get(i["id"])
            status = f" [patient marked done {tick['on']}]" if tick else ""
            lines.append(f"- {i['title']} ({i['url']}){status}")
    lines.append(rec["attribution"])
    return "\n".join(lines).replace("<", "‹").replace(">", "›")
