"""Pandas loader for products.csv and candidate pre-filtering for the Gemini ranker.

The CSV has no explicit skin-type / condition columns, so candidates are scored from the
`highlights`, `ingredients` and category columns with transparent keyword rules.
"""
from __future__ import annotations

import ast
import re
from functools import lru_cache
from typing import Iterable

import pandas as pd

import config

# Keyword evidence per condition: (ingredients, highlight/name terms)
CONDITION_RULES: dict[str, dict[str, list[str]]] = {
    "acne": {
        "ingredients": ["salicylic acid", "benzoyl peroxide", "niacinamide", "azelaic acid", "zinc",
                        "sulfur", "tea tree", "retinol", "adapalene", "glycolic acid", "lactic acid"],
        "terms": ["acne", "blemish", "breakout", "pore", "oil control", "oil-free", "non-comedogenic",
                  "clarifying", "mattifying", "blackhead"],
    },
    "eczema": {
        "ingredients": ["ceramide", "colloidal oatmeal", "oat", "glycerin", "panthenol", "petrolatum",
                        "squalane", "shea butter", "hyaluronic", "allantoin", "cholesterol", "centella"],
        "terms": ["eczema", "sensitive", "barrier", "soothing", "dryness", "hypoallergenic",
                  "fragrance-free", "calming", "irritation", "redness", "repair"],
    },
    "pigmentation": {
        "ingredients": ["vitamin c", "ascorbic", "niacinamide", "tranexamic", "kojic", "azelaic",
                        "arbutin", "licorice", "retinol", "alpha arbutin", "glycolic acid", "zinc oxide",
                        "titanium dioxide"],
        "terms": ["dark spot", "hyperpigmentation", "discoloration", "uneven skin tone", "brightening",
                  "dullness", "radiance", "spf", "sunscreen", "tone"],
    },
    "normal": {
        "ingredients": ["glycerin", "hyaluronic", "ceramide", "zinc oxide", "titanium dioxide", "panthenol"],
        "terms": ["hydrating", "gentle", "daily", "spf", "sunscreen", "cleanser", "moisturizer",
                  "normal"],
    },
}

CONDITION_CATEGORIES: dict[str, set[str]] = {
    "acne": {"Blemish & Acne Treatments", "Face Serums", "Face Wash & Cleansers", "Moisturizers",
             "Exfoliators", "Facial Peels", "Toners", "Face Masks"},
    "eczema": {"Moisturizers", "Face Wash & Cleansers", "Face Serums", "Night Creams", "Mists & Essences"},
    "pigmentation": {"Face Serums", "Face Sunscreen", "Moisturizers", "Exfoliators", "Facial Peels",
                     "Face Wash & Cleansers", "Eye Creams & Treatments"},
    "normal": {"Face Wash & Cleansers", "Moisturizers", "Face Sunscreen"},
}

# Product types that don't make sense for a facial skin recommendation
EXCLUDED_TERTIARY = {"Hair Removal", "Teeth Whitening", "Beauty Supplements", "Holistic Wellness",
                     "Facial Rollers", "Facial Cleansing Brushes", "Blotting Papers", "For Body",
                     "Body Sunscreen", "BB & CC Creams", "Decollete & Neck Creams"}
EXCLUDED_SECONDARY = {"Value & Gift Sets", "High Tech Tools", "Wellness", "Lip Balms & Treatments",
                      "Self Tanners", "Mini Size", "Shop by Concern"}

SKIN_TYPE_TOKENS = {
    "oily": ["oily"], "dry": ["dry"], "combination": ["combo", "combination"],
    "normal": ["normal"], "sensitive": ["sensitive"],
}


def _parse_list(value) -> list[str]:
    if isinstance(value, list):
        return [str(v) for v in value]
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = ast.literal_eval(value)
        if isinstance(parsed, (list, tuple)):
            return [str(v) for v in parsed]
        return [str(parsed)]
    except (ValueError, SyntaxError):
        return [value]


@lru_cache(maxsize=1)
def load_catalog() -> pd.DataFrame:
    """Load once, keep facial-skincare rows, and pre-compute lowercase search text."""
    df = pd.read_csv(config.CATALOG_PATH)
    df = df[df["primary_category"] == "Skincare"].copy()
    df = df[~df["secondary_category"].isin(EXCLUDED_SECONDARY)]
    df = df[~df["tertiary_category"].isin(EXCLUDED_TERTIARY)]
    df["highlights_list"] = df["highlights"].map(_parse_list)
    df["ingredients_text"] = df["ingredients"].map(lambda v: " ".join(_parse_list(v)))
    df["hl_l"] = df["highlights_list"].map(lambda xs: " | ".join(xs).lower())
    df["ing_l"] = df["ingredients_text"].str.lower()
    df["name_l"] = df["product_name"].fillna("").str.lower()
    df["cat_l"] = (df["secondary_category"].fillna("") + " " + df["tertiary_category"].fillna("")).str.lower()
    df["rating"] = df["rating"].fillna(0.0)
    df["reviews"] = df["reviews"].fillna(0.0)
    return df.reset_index(drop=True)


def _has(text: str, kw: str) -> bool:
    return kw in text


def _score_row(row, condition: str, skin_type: str | None, symptoms: Iterable[str]) -> float:
    rules = CONDITION_RULES[condition]
    score = 0.0
    score += 2.0 * sum(_has(row.ing_l, k) for k in rules["ingredients"])
    score += 3.0 * sum(_has(row.hl_l + " " + row.name_l + " " + row.cat_l, k) for k in rules["terms"])
    if row.tertiary_category in CONDITION_CATEGORIES[condition]:
        score += 4.0

    if skin_type:
        toks = SKIN_TYPE_TOKENS.get(skin_type.lower(), [])
        if any(f"best for" in row.hl_l and t in row.hl_l for t in toks):
            score += 4.0
    sym = {s.lower() for s in symptoms}
    if sym & {"itching", "burning / stinging", "redness"}:
        if "fragrance-free" in row.hl_l or "hypoallergenic" in row.hl_l:
            score += 3.0
        if "alcohol denat" in row.ing_l:
            score -= 3.0
    if "dryness / flaking" in sym and ("moisturizers" in row.cat_l or "ceramide" in row.ing_l):
        score += 3.0
    if "acne-like spots" in sym and "non-comedogenic" in row.hl_l:
        score += 2.0
    if "dark patches" in sym and ("spf" in row.hl_l or "sunscreen" in row.cat_l):
        score += 2.0

    # Quality prior: rating weighted by review volume (small, so evidence dominates)
    if row.rating > 0:
        score += (row.rating - 3.5) * min(row.reviews, 200) / 100.0
    # Rows without any ingredient/highlight text can't be justified - demote
    if not row.ing_l and not row.hl_l:
        score -= 5.0
    return score


def get_candidates(condition: str, skin_type: str | None = None,
                   symptoms: Iterable[str] = (), limit: int | None = None) -> list[dict]:
    """Return up to `limit` candidate products (as plain dicts) for Gemini to rank."""
    limit = limit or config.CANDIDATE_LIMIT
    condition = condition.lower()
    if condition not in CONDITION_RULES:
        raise ValueError(f"Unknown condition: {condition}")
    df = load_catalog()
    skin_type = skin_type if skin_type and skin_type != "None" else None
    symptoms = [s for s in symptoms if s and s != "None"]

    scored = df.assign(score_=[_score_row(r, condition, skin_type, symptoms) for r in df.itertuples()])
    scored = scored[scored["score_"] > 0].sort_values("score_", ascending=False)
    # one product per brand+name family keeps the shortlist diverse
    scored = scored.drop_duplicates(subset=["brand_name", "product_name"]).head(limit)

    out = []
    for r in scored.itertuples():
        out.append({
            "product_id": r.product_id,
            "product_name": r.product_name,
            "brand_name": r.brand_name,
            "price_usd": float(r.price_usd),
            "rating": round(float(r.rating), 2) if r.rating else None,
            "reviews": int(r.reviews) if r.reviews else 0,
            "category": f"{r.secondary_category} / {r.tertiary_category}",
            "highlights": r.highlights_list[:8],
            "ingredients_excerpt": r.ingredients_text[:350],
        })
    return out


def get_products_by_ids(ids: Iterable[str]) -> dict[str, dict]:
    """Look up verified CSV fields for ids returned by Gemini (grounding enforcement)."""
    df = load_catalog()
    sub = df[df["product_id"].isin(list(ids))]
    return {
        r.product_id: {
            "product_name": r.product_name, "brand_name": r.brand_name,
            "price_usd": float(r.price_usd),
            "rating": round(float(r.rating), 2) if r.rating else None,
            "reviews": int(r.reviews) if r.reviews else 0,
            "category": f"{r.secondary_category} / {r.tertiary_category}",
            "highlights": r.highlights_list[:6],
            "ingredients": r.ingredients_text[:450] if r.ingredients_text else "",
        } for r in sub.itertuples()
    }


def search_catalog_choices(query: str = "", limit: int = 120) -> list[str]:
    """Return formatted 'Brand — Product ($Price) [product_id]' choices from products.csv."""
    df = load_catalog()
    q = (query or "").strip().lower()
    if q:
        mask = df["name_l"].str.contains(q, regex=False) | df["brand_name"].fillna("").str.lower().str.contains(q, regex=False)
        sub = df[mask]
    else:
        sub = df
    sub = sub.sort_values("reviews", ascending=False).drop_duplicates(subset=["brand_name", "product_name"]).head(limit)
    return [
        f"{r.brand_name} — {r.product_name} (${float(r.price_usd):.2f}) [{r.product_id}]"
        for r in sub.itertuples()
    ]


def extract_product_id_from_choice(choice: str | None) -> str | None:
    if not choice or "[" not in choice or not choice.endswith("]"):
        return None
    return choice.rsplit("[", 1)[-1][:-1].strip()


def get_product_full_by_id(product_id: str) -> dict | None:
    """Return full verified CSV metadata for a single product_id."""
    df = load_catalog()
    sub = df[df["product_id"] == product_id]
    if sub.empty:
        return None
    r = next(sub.itertuples())
    return {
        "product_id": r.product_id,
        "product_name": r.product_name,
        "brand_name": r.brand_name,
        "price_usd": float(r.price_usd),
        "rating": round(float(r.rating), 2) if r.rating else None,
        "reviews": int(r.reviews) if r.reviews else 0,
        "category": f"{r.secondary_category} / {r.tertiary_category}",
        "highlights": r.highlights_list[:8],
        "ingredients": r.ingredients_text[:1200] if r.ingredients_text else "",
    }
