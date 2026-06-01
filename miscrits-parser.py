import asyncio
import csv
import json
import re
from typing import Any, Dict, List, Optional, Tuple

from bs4 import BeautifulSoup
from playwright.async_api import async_playwright, Page


BASE_URL = "https://worldofmiscrits.com/miscripedia/{id}"
START_ID = 1
END_ID = 665

OUT_FILE = "miscrits.jsonl"

# Be polite (and avoid rate-limits)
MAX_CONCURRENCY = 6
DELAY_BETWEEN_REQUESTS_SEC = 0.15
RETRIES = 3
NAV_TIMEOUT_MS = 45000
ELEMENT_TOKENS = ("Lightning", "Nature", "Water", "Earth", "Fire", "Wind")
MISCRIT_SECOND_ELEMENT_MAGIC = "__none__"


def normalize_attack_times_csv(attacks_csv: str = "miscrits_attacks.csv") -> None:
    with open(attacks_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        rows = list(reader)

    if "times" not in fieldnames:
        return

    updated = 0
    for row in rows:
        if str(row.get("times") or "").strip() == "":
            row["times"] = "1"
            updated += 1

    if updated == 0:
        return

    with open(attacks_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[normalize_attack_times_csv] updated rows: {updated}")


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def to_int_or_none(s: str) -> Optional[int]:
    s = norm_ws(s)
    if not s or s in {"--", "—", "-"}:
        return None
    s2 = re.sub(r"[^\d]", "", s)
    return int(s2) if s2 else None


def parse_percent(s: str) -> Optional[int]:
    s = norm_ws(s)
    m = re.search(r"(\d+)\s*%", s)
    if m:
        return int(m.group(1))
    return to_int_or_none(s)


def keyify(label: str) -> str:
    return norm_ws(label).lower().replace("/", "_").replace(" ", "_")


def is_missing_miscrit_name(name: Optional[str]) -> bool:
    n = norm_ws(name or "").lower()
    return (not n) or ("not found" in n)


def find_text_after_label(soup: BeautifulSoup, label: str) -> Optional[str]:
    """
    Searches for patterns like:
      "Type Fire" / "Type: Fire" / <span>Type</span><span>Fire</span>
    Returns the first plausible value after label.
    """
    # 1) Try in combined text (fast + robust)
    text = norm_ws(soup.get_text(" "))
    # e.g. "Type Fire" or "Type: Fire"
    m = re.search(rf"\b{re.escape(label)}\b\s*:?\s*([A-Za-z]+)", text, flags=re.IGNORECASE)
    if m:
        return m.group(1)

    # 2) Try DOM adjacency: element that contains the label, then next sibling
    candidates = soup.find_all(string=re.compile(rf"^\s*{re.escape(label)}\s*$", re.I))
    for c in candidates:
        parent = c.parent
        # next sibling text
        nxt = parent.find_next_sibling()
        if nxt:
            val = norm_ws(nxt.get_text(" "))
            if val:
                return val.split(" ")[0]

        # sometimes label and value are in same parent
        val2 = norm_ws(parent.get_text(" "))
        m2 = re.search(rf"\b{re.escape(label)}\b\s*:?\s*([A-Za-z]+)", val2, flags=re.IGNORECASE)
        if m2:
            return m2.group(1)

    return None


def count_bars_from_container(stat_container) -> Optional[int]:
    """
    Attempts multiple common patterns to count 1..5 "filled" bars.
    Returns None if it can't confidently detect.
    """
    if not stat_container:
        return None

    # Pattern 0: Tailwind-style 5 segments where empty segments are amber shades.
    # Example: <div class="flex justify-start"> <div class="... bg-purple-500"></div> ... </div>
    direct_children = stat_container.find_all(recursive=False) if hasattr(stat_container, "find_all") else []
    if direct_children:
        bar_like = []
        for child in direct_children:
            classes = child.get("class", []) or []
            cls = " ".join(classes).lower()
            if "bg-" in cls:
                bar_like.append(cls)
        if bar_like:
            filled = 0
            for cls in bar_like:
                if "bg-amber-50/50" in cls or "bg-amber-50" in cls:
                    continue
                filled += 1
            return max(0, min(5, filled))

    # Pattern A: segments with classes like filled/active/on
    filled = stat_container.select(".filled, .active, .on, .bar--filled, .stat__bar--filled")
    if filled:
        return max(1, min(5, len(filled)))

    # Pattern B: segments are repeated div/span elements; filled have inline style or class
    segments = stat_container.select("span, div")
    if segments:
        # count those that look "non-empty"
        filled_guess = []
        for seg in segments:
            cls = " ".join(seg.get("class", [])).lower()
            style = (seg.get("style") or "").lower()
            if any(k in cls for k in ["filled", "active", "on"]) or ("opacity" in style and "0" not in style):
                filled_guess.append(seg)
        if filled_guess:
            return max(1, min(5, len(filled_guess)))

    # Pattern C: width percent bar (map 0-100 to 1-5)
    bar = stat_container.select_one("[style*='width']")
    if bar:
        style = bar.get("style") or ""
        m = re.search(r"width\s*:\s*(\d+)%", style)
        if m:
            pct = int(m.group(1))
            return max(1, min(5, round(pct / 20)))

    # Pattern D: aria-valuenow / progress
    prog = stat_container.select_one("[aria-valuenow]")
    if prog:
        try:
            v = float(prog.get("aria-valuenow"))
            vmax = float(prog.get("aria-valuemax") or 5)
            # if vmax is 5 already, great
            if vmax > 0:
                scaled = round((v / vmax) * 5)
                return max(1, min(5, int(scaled)))
        except Exception:
            pass

    return None


def extract_name(soup: BeautifulSoup) -> Optional[str]:
    rarity_words = {"common", "rare", "epic", "legendary", "exotic"}
    banned_words = rarity_words | {"miscrit", "lore", "stats", "abilities", "updates", "rankings", "play", "now"}

    # Prefer the page name heading used by this site.
    for sel in [
        "h2.text-miscrits-brown",
        "h2.font-boris.text-miscrits-brown",
        "h1",
        ".miscrit-name",
        ".title",
        ".page-title",
        "[data-testid='miscrit-name']",
    ]:
        el = soup.select_one(sel)
        if el:
            name = norm_ws(el.get_text(" "))
            low = name.lower()
            if name and len(name) <= 50 and low not in banned_words and "not found" not in low:
                return name

    # Fallback: allow multi-word names (e.g. "Light Nibbles").
    name_re = re.compile(r"^[A-Za-z][A-Za-z\s'-.]{1,48}$")
    for tag in soup.find_all(["h2", "h3", "div", "span"]):
        txt = norm_ws(tag.get_text(" "))
        low = txt.lower()
        if not txt or not name_re.match(txt):
            continue
        if low in banned_words or "not found" in low:
            continue
        return txt

    return None


def extract_element(soup: BeautifulSoup) -> Optional[str]:
    # The site screenshot shows "Type Fire"
    el = find_text_after_label(soup, "Type")
    if el:
        return el.capitalize()

    # fallback: "Element"
    el2 = find_text_after_label(soup, "Element")
    if el2:
        return el2.capitalize()

    # fallback: any badge-like element
    badge = soup.select_one(".type, .element, .miscrit-type, [data-element], [data-type]")
    if badge:
        val = badge.get("data-element") or badge.get("data-type") or norm_ws(badge.get_text(" "))
        if val:
            return val.split()[0].capitalize()

    return None


def split_miscrit_elements(raw_element: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    if raw_element is None:
        return None, None
    compact = "".join(ch for ch in norm_ws(raw_element) if ch.isalpha())
    if compact == "":
        return None, None

    compact_low = compact.lower()
    token_map = {token.lower(): token for token in ELEMENT_TOKENS}
    for primary in ELEMENT_TOKENS:
        primary_low = primary.lower()
        if not compact_low.startswith(primary_low):
            continue
        suffix_low = compact_low[len(primary_low) :]
        if suffix_low == "":
            return token_map[primary_low], None
        secondary = token_map.get(suffix_low)
        if secondary is not None:
            return token_map[primary_low], secondary

    return compact.capitalize(), None


def extract_stats(soup: BeautifulSoup) -> Dict[str, int]:
    """
    Returns a dict of stats with values 1..5.
    Uses label+bar rows if found; falls back to ordered bars.
    """
    stats: Dict[str, int] = {}

    stats_block = soup.select_one(".stats, .miscrit-stats, #stats, [data-testid='stats']")
    if not stats_block:
        # Sometimes stats live near a header "Stats"
        stats_header = soup.find(string=re.compile(r"^\s*Stats\s*$", re.I))
        if stats_header:
            stats_block = stats_header.parent.find_parent()  # best effort

    if not stats_block:
        stats_block = soup

    # Labeled rows attempt
    for row in stats_block.select(".stat-row, .row, li, .stat, .stats-row"):
        label_el = row.select_one(".label, .name, .stat-name")
        bar_el = row.select_one(".bar, .bars, .meter, .stat-bars, .progress, .stat-bar")
        if not label_el or not bar_el:
            continue
        k = keyify(label_el.get_text(" "))
        v = count_bars_from_container(bar_el)
        if v is not None:
            stats[k] = v

    if stats:
        return stats

    # Tailwind screenshot pattern:
    # <div>Stat Label</div>
    # <div class="flex justify-start">5 segments</div>
    stat_aliases = {
        "health": {"health", "hp"},
        "speed": {"speed"},
        "elemental_attack": {"elemental attack"},
        "elemental_defense": {"elemental defense"},
        "physical_attack": {"physical attack"},
        "physical_defense": {"physical defense"},
    }

    label_lookup: Dict[str, str] = {}
    for key, aliases in stat_aliases.items():
        for alias in aliases:
            label_lookup[alias] = key

    label_re = re.compile(r"^\s*(health|hp|speed|elemental attack|elemental defense|physical attack|physical defense)\s*$", re.I)
    for txt_node in stats_block.find_all(string=label_re):
        label = norm_ws(str(txt_node)).lower()
        stat_key = label_lookup.get(label)
        if not stat_key:
            continue

        parent = txt_node.parent
        if not parent:
            continue

        bar_container = parent.find_next_sibling(
            lambda tag: tag.name in {"div", "span"} and "justify-start" in " ".join(tag.get("class", []))
        )
        if not bar_container:
            continue

        v = count_bars_from_container(bar_container)
        if v is not None:
            stats[stat_key] = v

    if stats:
        return stats

    # Ordered fallback (your UI shows exactly 6 stats)
    ordered_keys = [
        "health",
        "speed",
        "elemental_attack",
        "elemental_defense",
        "physical_attack",
        "physical_defense",
    ]
    bar_groups = stats_block.select(".bars, .bar-group, .meter, .progress, .stat-bar")
    for k, g in zip(ordered_keys, bar_groups):
        v = count_bars_from_container(g)
        if v is not None:
            stats[k] = v

    return stats


def extract_abilities(soup: BeautifulSoup) -> List[str]:
    """
    Parse abilities from the real page UI (name chips/list).
    The website does not expose an abilities data table in DOM.
    """
    abilities: List[str] = []
    # Abilities are rendered as UI chips/items with hover tooltips.
    # We collect names here; details are enriched by hover later.
    abilities_block = None
    # locate by heading text
    h = soup.find(string=re.compile(r"^\s*Abilities\s*$", re.I))
    if h:
        abilities_block = h.parent.find_parent()

    if not abilities_block:
        abilities_block = soup.select_one(".abilities, #abilities, [data-testid='abilities']")

    if abilities_block:
        # find clickable/label items
        items = abilities_block.select("a, li, .ability, .ability-item, .skill")
        names: List[str] = []
        seen = set()
        for it in items:
            txt = norm_ws(it.get_text(" "))
            # filter obvious non-ability words
            if not (2 <= len(txt) <= 40):
                continue
            if any(w in txt.lower() for w in ["abilities", "stats", "evolutions"]):
                continue
            if txt in seen:
                continue
            seen.add(txt)
            names.append(txt)
        abilities.extend(names)

    return abilities


def parse_ability_tooltip_text(tooltip_text: str, ability_name: str) -> Optional[str]:
    lines = [norm_ws(x) for x in (tooltip_text or "").splitlines() if norm_ws(x)]
    if not lines:
        return None

    # Prefer the first non-name line as description.
    for line in lines:
        if line.lower() == ability_name.lower():
            continue
        if re.search(r"^\s*(ap|accuracy)\s*:", line, flags=re.I):
            continue
        if line.lower() in {"enchant", "effect"}:
            continue
        return line

    return None


async def enrich_abilities_from_hover(page: Page, abilities: List[str]) -> List[str]:
    if not abilities:
        return abilities

    # Try to scope hovers to the Abilities section to avoid matching same text elsewhere
    abilities_scope = page.locator("text=Abilities").first
    scope_root = None
    try:
        # go up a bit to find a reasonable container
        scope_root = abilities_scope.locator("xpath=ancestor-or-self::section[1] | ancestor-or-self::div[1]").first
    except Exception:
        scope_root = None

    # A direct locator for *visible* radix tooltip content
    radix_open_locator = page.locator(
        "div[data-radix-popper-content-wrapper] div[data-state='open']"
    )

    descriptions: List[str] = []

    for name in abilities:
        name = norm_ws(name)
        if not name:
            continue

        # Find the clickable ability element by its visible text
        # Prefer searching inside the scope if possible.
        if scope_root:
            loc = scope_root.get_by_text(name, exact=True).first
        else:
            loc = page.get_by_text(name, exact=True).first

        try:
            if await loc.count() == 0:
                continue

            # Hover to open tooltip
            await loc.hover(timeout=2500)

            # Wait for radix tooltip to open
            await radix_open_locator.first.wait_for(state="visible", timeout=2500)

            tooltip_text = norm_ws(await radix_open_locator.first.inner_text())

            description = parse_ability_tooltip_text(tooltip_text, ability_name=name)
            descriptions.append(description or "")

        except Exception:
            # If hover fails (offscreen, etc.), try scrolling it into view and retry once
            try:
                await loc.scroll_into_view_if_needed(timeout=1500)
                await loc.hover(timeout=2500)
                await radix_open_locator.first.wait_for(state="visible", timeout=2500)
                tooltip_text = norm_ws(await radix_open_locator.first.inner_text())
                description = parse_ability_tooltip_text(tooltip_text, ability_name=name)
                descriptions.append(description or "")
            except Exception:
                descriptions.append("")
                continue

    return descriptions


async def fetch_and_parse(page: Page, miscrit_id: int) -> Tuple[int, Optional[Dict[str, Any]], Optional[str]]:
    url = BASE_URL.format(id=miscrit_id)
    last_err: Optional[str] = None

    for attempt in range(1, RETRIES + 1):
        try:
            await page.goto(url, wait_until="networkidle", timeout=NAV_TIMEOUT_MS)
            html = await page.content()
            soup = BeautifulSoup(html, "lxml")

            name = extract_name(soup)
            element_raw = extract_element(soup)
            element_1, element_2 = split_miscrit_elements(element_raw)
            stats = extract_stats(soup)
            abilities = extract_abilities(soup)
            abilities = await enrich_abilities_from_hover(page, abilities)

            # Skip invalid ids/pages that are not real miscrits.
            if is_missing_miscrit_name(name):
                raise ValueError("Miscrit not found")

            data = {
                "id": miscrit_id,
                "url": url,
                "name": name,
                "element": element_1,
                "element_1": element_1,
                "element_2": element_2 or MISCRIT_SECOND_ELEMENT_MAGIC,
                "stats": stats,
                "abilities": abilities,
            }
            return miscrit_id, data, None
        except Exception as e:
            last_err = f"Attempt {attempt}/{RETRIES} failed: {type(e).__name__}: {e}"
            # small backoff
            await asyncio.sleep(0.6 * attempt)

    return miscrit_id, None, last_err


async def worker(name: str, browser, queue: asyncio.Queue, out_fp, lock: asyncio.Lock):
    page = await browser.new_page()
    while True:
        item = await queue.get()
        if item is None:
            queue.task_done()
            break

        miscrit_id = item
        await asyncio.sleep(DELAY_BETWEEN_REQUESTS_SEC)

        mid, data, err = await fetch_and_parse(page, miscrit_id)

        async with lock:
            if data:
                out_fp.write(json.dumps(data, ensure_ascii=False) + "\n")
                out_fp.flush()
                print(f"[OK] {mid} {data.get('name')} ({data.get('element')})")
            else:
                print(f"[FAIL] {mid} {err}")

        queue.task_done()

    await page.close()


async def main():
    normalize_attack_times_csv("miscrits_attacks.csv")

    queue: asyncio.Queue = asyncio.Queue()
    for i in range(START_ID, END_ID + 1):
        queue.put_nowait(i)

    lock = asyncio.Lock()

    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="chromium", headless=True)
        with open(OUT_FILE, "w", encoding="utf-8") as out_fp:
            workers = [
                asyncio.create_task(worker(f"w{i+1}", browser, queue, out_fp, lock))
                for i in range(MAX_CONCURRENCY)
            ]

            # signal workers to stop
            for _ in workers:
                queue.put_nowait(None)

            await queue.join()
            for w in workers:
                await w

        await browser.close()

    print(f"\nDone. Wrote: {OUT_FILE}")


if __name__ == "__main__":
    asyncio.run(main())
