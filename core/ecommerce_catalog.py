"""Verified e-commerce link resolution, URL validation, and live PKR pricing."""
from __future__ import annotations

import logging
import re
import time
from typing import Any
from urllib.parse import urlparse

import httpx

log = logging.getLogger(__name__)

_FX_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}
_PK_STORE_CACHE: dict[str, Any] = {"ts": 0.0, "items": []}
_CACHE_TTL_SECONDS = 6 * 3600

# Verified Pakistani skincare official Shopify storefronts exposing live /products.json
PK_STORES: list[dict[str, str]] = [
    {"brand": "Jenpharm", "retailer": "Jenpharm Official (PK)", "base_url": "https://www.jenpharm.com"},
    {"brand": "Accufix Cosmetics", "retailer": "Accufix Cosmetics Official (PK)", "base_url": "https://accufixcosmetics.com"},
    {"brand": "Conatural", "retailer": "Conatural Official (PK)", "base_url": "https://www.conaturalintl.com"},
    {"brand": "Organic Traveller", "retailer": "Organic Traveller Official (PK)", "base_url": "https://organictraveller.store"},
]

_BAD_URL_HOSTS = ("google.", "bing.", "yahoo.", "duckduckgo.")
_BAD_URL_FRAGMENTS = ("/search", "/catalogsearch", "?q=", "&q=", "?s=", "&s=")


def format_pkr(amount: float | int | None) -> str:
    """Format a PKR amount cleanly as e.g. ₨2,500."""
    if amount is None:
        return "Price unavailable"
    return f"₨{round(float(amount)):,}"


def validate_purchase_url(url: str | None) -> bool:
    """Ensure URL is an HTTPS direct product page (never a search page or generic homepage)."""
    if not url or not isinstance(url, str):
        return False
    u = url.strip()
    try:
        parsed = urlparse(u)
    except ValueError:
        return False
    if parsed.scheme != "https" or not parsed.netloc:
        return False
    host = parsed.netloc.lower()
    if any(b in host for b in _BAD_URL_HOSTS):
        return False
    path = (parsed.path or "").strip()
    if path in ("", "/"):
        return False
    low = u.lower()
    if any(frag in low for frag in _BAD_URL_FRAGMENTS):
        return False
    return True


def get_usd_to_pkr_rate() -> dict[str, Any] | None:
    """Fetch live USD -> PKR exchange rate with 6h cache. Returns None if offline/unavailable."""
    now = time.time()
    if _FX_CACHE["data"] is not None and (now - _FX_CACHE["ts"]) < _CACHE_TTL_SECONDS:
        return _FX_CACHE["data"]
    try:
        resp = httpx.get("https://open.er-api.com/v6/latest/USD", timeout=8.0)
        resp.raise_for_status()
        payload = resp.json()
        rate = float(payload["rates"]["PKR"])
        updated_at = str(payload.get("time_last_update_utc") or "Live rate")
        data = {"rate": rate, "updated_at": updated_at}
        _FX_CACHE["ts"] = now
        _FX_CACHE["data"] = data
        return data
    except Exception as e:
        log.warning("Live USD->PKR FX fetch failed: %s", e)
        return _FX_CACHE["data"]


def _strip_html(raw: str) -> str:
    txt = re.sub(r"<[^>]+>", " ", raw or "")
    return re.sub(r"\s+", " ", txt).strip()


def get_verified_pk_products() -> list[dict[str, Any]]:
    """Fetch real product listings, PKR prices, images, and availability from verified PK stores."""
    now = time.time()
    if _PK_STORE_CACHE["items"] and (now - _PK_STORE_CACHE["ts"]) < _CACHE_TTL_SECONDS:
        return _PK_STORE_CACHE["items"]

    items: list[dict[str, Any]] = []
    for store in PK_STORES:
        url = f"{store['base_url']}/products.json?limit=50"
        try:
            resp = httpx.get(url, timeout=10.0, follow_redirects=True)
            if resp.status_code != 200:
                continue
            for p in resp.json().get("products", []):
                handle = (p.get("handle") or "").strip()
                title = (p.get("title") or "").strip()
                if not handle or not title:
                    continue
                product_url = f"{store['base_url']}/products/{handle}"
                if not validate_purchase_url(product_url):
                    continue
                variants = p.get("variants") or []
                v0 = variants[0] if variants else {}
                try:
                    price_pkr = float(v0.get("price")) if v0.get("price") is not None else None
                except (TypeError, ValueError):
                    price_pkr = None
                in_stock = any(bool(v.get("available")) for v in variants) if variants else False
                images = p.get("images") or []
                img_url = images[0].get("src") if images else None
                desc = _strip_html(p.get("body_html") or "")[:220]
                items.append({
                    "brand_name": store["brand"],
                    "retailer": store["retailer"],
                    "product_title": title,
                    "category": (p.get("product_type") or "Skincare").strip() or "Skincare",
                    "purchase_url": product_url,
                    "image_url": img_url,
                    "price_pkr": price_pkr,
                    "availability": "In Stock (Pakistan)" if in_stock else "Out of Stock",
                    "in_stock": in_stock,
                    "description": desc,
                })
        except Exception as e:
            log.warning("Failed to fetch PK store %s: %s", store["base_url"], e)

    if items:
        _PK_STORE_CACHE["ts"] = now
        _PK_STORE_CACHE["items"] = items
    return items


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(t) > 1}


def match_pk_retailers(brand_name: str, product_title: str) -> list[dict[str, Any]]:
    """Find matching verified Pakistani store listings for a given brand + product title."""
    items = get_verified_pk_products()
    if not items:
        return []
    b_low = (brand_name or "").strip().lower()
    t_toks = _tokens(product_title)
    if not t_toks:
        return []

    matches: list[tuple[float, dict[str, Any]]] = []
    for it in items:
        it_brand = it["brand_name"].lower()
        brand_hit = bool(b_low and (b_low in it_brand or it_brand in b_low))
        it_toks = _tokens(it["product_title"])
        overlap = len(t_toks & it_toks)
        ratio = overlap / max(1, len(t_toks))
        if (brand_hit and (overlap >= 2 or ratio >= 0.5)) or ratio >= 0.75:
            score = (2.0 if brand_hit else 0.0) + ratio + (0.2 if it["in_stock"] else 0.0)
            matches.append((score, it))

    matches.sort(key=lambda x: x[0], reverse=True)
    return [m[1] for m in matches[:3]]


def enrich_with_ecommerce(
    brand_name: str,
    product_title: str,
    price_usd: float | None = None,
) -> dict[str, Any]:
    """Attach verified direct purchase URL(s), image, availability, and PKR pricing."""
    pk_matches = match_pk_retailers(brand_name, product_title)
    if pk_matches:
        best = pk_matches[0]
        pkr = best.get("price_pkr")
        retailer_options = [
            {
                "retailer": m["retailer"],
                "price_pkr": m["price_pkr"],
                "price_display": format_pkr(m["price_pkr"]),
                "purchase_url": m["purchase_url"],
                "availability": m["availability"],
            }
            for m in pk_matches
            if validate_purchase_url(m.get("purchase_url"))
        ]
        return {
            "purchase_url": best["purchase_url"] if validate_purchase_url(best["purchase_url"]) else None,
            "image_url": best.get("image_url"),
            "description": best.get("description") or "",
            "retailer": best["retailer"],
            "availability": best["availability"],
            "price_pkr": pkr,
            "price_display": format_pkr(pkr),
            "original_price": pkr,
            "original_currency": "PKR",
            "fx_rate": None,
            "fx_updated_at": None,
            "is_imported": False,
            "retailer_options": retailer_options,
        }

    # Imported / catalog fallback: convert verified USD price to PKR using live FX rate (never fabricate URL)
    if price_usd is not None and price_usd > 0:
        fx = get_usd_to_pkr_rate()
        if fx and fx.get("rate"):
            pkr_val = float(price_usd) * float(fx["rate"])
            return {
                "purchase_url": None,
                "image_url": None,
                "description": "",
                "retailer": "Imported Catalog (Verified INCI)",
                "availability": "Imported (No direct PK store link)",
                "price_pkr": round(pkr_val),
                "price_display": format_pkr(pkr_val),
                "original_price": round(float(price_usd), 2),
                "original_currency": "USD",
                "fx_rate": round(float(fx["rate"]), 2),
                "fx_updated_at": fx["updated_at"],
                "is_imported": True,
                "retailer_options": [],
            }
        return {
            "purchase_url": None,
            "image_url": None,
            "description": "",
            "retailer": "Imported Catalog (Verified INCI)",
            "availability": "Imported (FX rate offline)",
            "price_pkr": None,
            "price_display": "Price unavailable",
            "original_price": round(float(price_usd), 2),
            "original_currency": "USD",
            "fx_rate": None,
            "fx_updated_at": None,
            "is_imported": True,
            "retailer_options": [],
        }

    return {
        "purchase_url": None,
        "image_url": None,
        "description": "",
        "retailer": "Unverified retailer",
        "availability": "Purchase link unavailable",
        "price_pkr": None,
        "price_display": "Price unavailable",
        "original_price": None,
        "original_currency": None,
        "fx_rate": None,
        "fx_updated_at": None,
        "is_imported": False,
        "retailer_options": [],
    }
