import argparse
import asyncio
import json
import re
import urllib.request
from typing import Any, Dict, List, Optional, Sequence

from bs4 import BeautifulSoup
from playwright.async_api import Page, async_playwright


RARITIES = {"common", "rare", "epic", "legendary", "exotic"}
SECTION_WORDS = {
    "abilities",
    "stats",
    "lore",
    "evolutions",
    "miscripedia",
    "updates",
    "rankings",
    "play",
    "now",
    "type",
    "element",
    "world of creatures",
    "miscrits: world of creatures",
}


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip()


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str, rows: Sequence[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def is_rarity_name(name: Optional[str]) -> bool:
    return norm_ws(name or "").lower() in RARITIES


def is_bad_site_title_name(name: Optional[str]) -> bool:
    low = norm_ws(name or "").lower()
    return "world of creatures" in low or low == "miscrits"


def has_empty_abilities(row: Dict[str, Any]) -> bool:
    abilities = row.get("abilities")
    if not abilities:
        return True
    if not isinstance(abilities, list):
        return True
    return all(not norm_ws(str(x)) for x in abilities)


def fetch_catalog_map() -> Dict[int, Dict[str, Any]]:
    url = "https://worldofmiscrits.com/miscrits.json"
    with urllib.request.urlopen(url, timeout=60) as r:
        data = json.load(r)
    out: Dict[int, Dict[str, Any]] = {}
    for item in data:
        try:
            out[int(item.get("id"))] = item
        except Exception:
            continue
    return out


def apply_catalog_fallback(row: Dict[str, Any], catalog_map: Dict[int, Dict[str, Any]]) -> bool:
    try:
        rid = int(row.get("id"))
    except Exception:
        return False
    rec = catalog_map.get(rid)
    if not rec:
        return False

    changed = False

    # Fix bad names from canonical names list.
    if is_rarity_name(row.get("name")) or is_bad_site_title_name(row.get("name")):
        names = rec.get("names") or []
        if isinstance(names, list) and names:
            fixed_name = norm_ws(str(names[0]))
            if fixed_name:
                row["name"] = fixed_name
                changed = True

    # Fill abilities with descriptions from canonical ability objects.
    if has_empty_abilities(row):
        abilities = rec.get("abilities") or []
        if isinstance(abilities, list):
            descs = [norm_ws(str(a.get("desc") or "")) for a in abilities if isinstance(a, dict)]
            descs = [d for d in descs if d]
            if descs:
                row["abilities"] = descs
                changed = True

    return changed


def clean_title_candidate(raw: str) -> Optional[str]:
    text = norm_ws(raw)
    if not text:
        return None
    for sep in ("|", " - ", " — ", " • "):
        if sep in text:
            text = norm_ws(text.split(sep)[0])
    text = re.sub(r"^\s*Miscrit[s]?\s*:\s*", "", text, flags=re.I)
    if not text:
        return None
    low = text.lower()
    if low in RARITIES or "not found" in low or low in SECTION_WORDS:
        return None
    if "world of creatures" in low:
        return None
    if len(text) > 50:
        return None
    if not re.search(r"[A-Za-z]", text):
        return None
    return text


def extract_better_name(soup: BeautifulSoup) -> Optional[str]:
    # Site-specific, most accurate selector for actual miscrit name.
    for sel in ("h2.text-miscrits-brown", "h2.font-boris.text-miscrits-brown", "h1"):
        el = soup.select_one(sel)
        if not el:
            continue
        text = norm_ws(el.get_text(" "))
        low = text.lower()
        if text and low not in RARITIES and low not in SECTION_WORDS and "not found" not in low:
            return text

    title_candidates: List[str] = []
    for sel, attr in (
        ("meta[property='og:title']", "content"),
        ("meta[name='twitter:title']", "content"),
    ):
        node = soup.select_one(sel)
        if node and node.get(attr):
            title_candidates.append(str(node.get(attr)))
    if soup.title and soup.title.get_text(strip=True):
        title_candidates.append(soup.title.get_text(" ", strip=True))

    for candidate in title_candidates:
        cleaned = clean_title_candidate(candidate)
        if cleaned:
            return cleaned

    text_re = re.compile(r"^[A-Za-z][A-Za-z\s'-.]{1,48}$")
    for tag in soup.find_all(["h1", "h2", "h3", "div", "span"]):
        text = norm_ws(tag.get_text(" "))
        if not text or not text_re.match(text):
            continue
        low = text.lower()
        if low in RARITIES or low in SECTION_WORDS or "not found" in low:
            continue
        # Prefer true names that are often 2+ words.
        return text
    return None


def extract_ability_names(soup: BeautifulSoup) -> List[str]:
    block = None
    heading = soup.find(string=re.compile(r"^\s*Abilities\s*$", re.I))
    if heading and getattr(heading, "parent", None):
        block = heading.parent.find_parent()
    if block is None:
        block = soup

    names: List[str] = []
    seen = set()

    # Preferred selectors from the current site UI.
    preferred = block.select(
        "a span.text-miscrits-brown, "
        "button span.text-miscrits-brown, "
        "span.text-miscrits-brown.overflow-wrap-anywhere"
    )
    candidates = preferred if preferred else block.select("a, li, .ability, .ability-item, .skill, button, span, div")

    for it in candidates:
        txt = norm_ws(it.get_text(" "))
        if not (2 <= len(txt) <= 40):
            continue
        low = txt.lower()
        if low in SECTION_WORDS or low in RARITIES:
            continue
        if re.search(r"^(ap|accuracy)\s*:", txt, flags=re.I):
            continue
        if txt in seen:
            continue
        seen.add(txt)
        names.append(txt)
    return names


def parse_description_from_tooltip(tooltip_text: str, ability_name: str) -> Optional[str]:
    lines = [norm_ws(x) for x in (tooltip_text or "").splitlines() if norm_ws(x)]
    if not lines:
        return None
    for line in lines:
        low = line.lower()
        if low == ability_name.lower():
            continue
        if re.search(r"^\s*(ap|accuracy)\s*:", line, flags=re.I):
            continue
        if low in {"enchant", "effect"}:
            continue
        if low in {"fire", "water", "nature", "earth", "air", "lightning", "dark", "light"}:
            continue
        return line.strip("\"' ")
    return None


async def get_tooltip_text(page: Page) -> str:
    # Primary: exact node that holds description text in the Radix hover card.
    desc_loc = page.locator(
        "div[data-radix-popper-content-wrapper] "
        "div[data-state='open'] "
        ".text-xs.text-gray-200.mb-2"
    ).first
    if await desc_loc.count() > 0:
        try:
            await desc_loc.wait_for(state="visible", timeout=1500)
            return norm_ws(await desc_loc.inner_text())
        except Exception:
            pass

    selectors = [
        "div[data-radix-popper-content-wrapper] div[data-state='open']",
        "[role='tooltip']",
        "div[data-state='open']",
    ]
    for sel in selectors:
        loc = page.locator(sel).first
        if await loc.count() == 0:
            continue
        try:
            await loc.wait_for(state="visible", timeout=1200)
            return norm_ws(await loc.inner_text())
        except Exception:
            continue
    return ""


async def hover_descriptions(page: Page, ability_names: List[str]) -> List[str]:
    results: List[str] = []
    for name in ability_names:
        loc = page.locator(
            "a:has(span.text-miscrits-brown), button:has(span.text-miscrits-brown)"
        ).filter(has_text=name).first
        if await loc.count() == 0:
            loc = page.get_by_text(name, exact=True).first
        description = ""
        try:
            if await loc.count() > 0:
                await loc.scroll_into_view_if_needed(timeout=1500)
                await loc.hover(timeout=2500)
                await page.wait_for_timeout(200)
                tooltip = await get_tooltip_text(page)
                if not tooltip:
                    # Some pages open ability details on click, not hover.
                    await loc.click(timeout=2500)
                    await page.wait_for_timeout(200)
                    tooltip = await get_tooltip_text(page)
                parsed = parse_description_from_tooltip(tooltip, ability_name=name)
                description = parsed or ""
        except Exception:
            description = ""
        results.append(description)
    return results


async def reparse_row(page: Page, row: Dict[str, Any], catalog_map: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
    # Prefer canonical JSON catalog fallback first (reliable for edge-case ids).
    if apply_catalog_fallback(row, catalog_map):
        return row

    url = row.get("url") or f"https://worldofmiscrits.com/miscripedia/{row.get('id')}"
    await page.goto(url, wait_until="networkidle", timeout=45000)
    html = await page.content()
    soup = BeautifulSoup(html, "lxml")

    if is_rarity_name(row.get("name")) or is_bad_site_title_name(row.get("name")):
        better_name = extract_better_name(soup)
        if better_name:
            row["name"] = better_name

    if has_empty_abilities(row) or is_rarity_name(row.get("name")) or is_bad_site_title_name(row.get("name")):
        names = extract_ability_names(soup)
        if names:
            row["abilities"] = await hover_descriptions(page, names)

    return row


def parse_ids(raw_ids: Optional[str]) -> List[int]:
    if not raw_ids:
        return []
    ids: List[int] = []
    for part in raw_ids.split(","):
        part = part.strip()
        if not part:
            continue
        ids.append(int(part))
    return ids


async def run(path: str, dry_run: bool, name_equals: Optional[str], ids_filter: List[int]) -> None:
    rows = load_jsonl(path)
    catalog_map: Dict[int, Dict[str, Any]] = {}
    try:
        catalog_map = fetch_catalog_map()
        print(f"Loaded catalog rows: {len(catalog_map)}")
    except Exception as e:
        print(f"Catalog fetch failed, continuing without it: {type(e).__name__}: {e}")
    if ids_filter:
        id_set = set(ids_filter)
        targets = [idx for idx, r in enumerate(rows) if int(r.get("id", -1)) in id_set]
    elif name_equals:
        needle = norm_ws(name_equals).lower()
        targets = [
            idx
            for idx, r in enumerate(rows)
            if norm_ws(str(r.get("name", ""))).lower() == needle
        ]
    else:
        targets = [
            idx
            for idx, r in enumerate(rows)
            if is_rarity_name(r.get("name")) or has_empty_abilities(r)
        ]

    print(f"Loaded {len(rows)} rows")
    print(f"Target rows: {len(targets)}")
    if not targets:
        print("Nothing to fix.")
        return

    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="chromium", headless=True)
        page = await browser.new_page()
        for n, idx in enumerate(targets, start=1):
            row = rows[idx]
            rid = row.get("id")
            try:
                rows[idx] = await reparse_row(page, row, catalog_map)
                print(f"[{n}/{len(targets)}] fixed id={rid}")
            except Exception as e:
                print(f"[{n}/{len(targets)}] failed id={rid}: {type(e).__name__}: {e}")
        await page.close()
        await browser.close()

    if dry_run:
        print("Dry-run: file not written.")
        return

    write_jsonl(path, rows)
    print(f"Updated: {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default="miscrits.jsonl")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--name-equals", default=None)
    parser.add_argument("--ids", default=None, help="Comma-separated id list, e.g. 419,451,457")
    args = parser.parse_args()
    asyncio.run(run(args.file, args.dry_run, args.name_equals, parse_ids(args.ids)))


if __name__ == "__main__":
    main()
