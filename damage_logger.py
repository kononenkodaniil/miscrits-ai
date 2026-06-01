#!/usr/bin/env python3
import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple


MISCRITS_CSV = Path("miscrits_miscrits.csv")
ATTACKS_CSV = Path("miscrits_attacks.csv")
RANGES_CSV = Path("stat_tier_numeric_ranges.csv")
OUT_CSV = Path("damage_relation_samples.csv")

STAT_KEYS = ("hp", "spd", "ea", "pa", "ed", "pd")
NAME_KEYS = ("name", "name_1", "name_2", "name_3", "name_4")


@dataclass
class MiscritResolved:
    miscrit_id: int
    matched_name: str
    base_name: str
    element: str
    rarity: str
    tiers: Dict[str, int]
    stats_numeric: Dict[str, float]


def load_rows(path: Path) -> List[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_stat_medians(path: Path) -> Dict[Tuple[str, int], float]:
    out: Dict[Tuple[str, int], float] = {}
    for row in load_rows(path):
        out[(row["stat"], int(row["tier"]))] = float(row["median"])
    return out


def build_name_index(miscrits_rows: List[dict]) -> Dict[str, dict]:
    idx: Dict[str, dict] = {}
    for row in miscrits_rows:
        for key in NAME_KEYS:
            value = (row.get(key) or "").strip()
            if value:
                idx[value.lower()] = row
    return idx


def resolve_miscrit(name: str, miscrits_rows: List[dict], medians: Dict[Tuple[str, int], float]) -> MiscritResolved:
    index = build_name_index(miscrits_rows)
    key = name.strip().lower()
    if key not in index:
        raise ValueError(f"Miscrit not found: {name}")

    row = index[key]
    tiers = {k: int(float(row[k])) for k in STAT_KEYS}
    stats_numeric = {k: medians[(k, tiers[k])] for k in STAT_KEYS}
    matched_name = next(((row.get(n) or "").strip() for n in NAME_KEYS if (row.get(n) or "").strip().lower() == key), row.get("name", ""))
    primary_element = (row.get("element_1") or row.get("element") or "").strip()
    secondary_element = (row.get("element_2") or "").strip()
    if secondary_element and secondary_element != "__none__":
        element_repr = f"{primary_element}/{secondary_element}"
    else:
        element_repr = primary_element

    return MiscritResolved(
        miscrit_id=int(row["id"]),
        matched_name=matched_name,
        base_name=row["name"],
        element=element_repr,
        rarity=row["rarity"],
        tiers=tiers,
        stats_numeric=stats_numeric,
    )


def resolve_attack(attacks_rows: List[dict], creature_id: int, attack_name: str) -> dict:
    key = attack_name.strip().lower()
    matches = [
        row
        for row in attacks_rows
        if int(float(row["creature_id"])) == creature_id and (row.get("name") or "").strip().lower() == key
    ]
    if not matches:
        raise ValueError(f"Attack '{attack_name}' not found for creature_id={creature_id}")
    if len(matches) > 1:
        # Prefer lower ability slot in case duplicates exist.
        matches.sort(key=lambda r: int(float(r.get("ability_slot") or 999)))
    return matches[0]


def ensure_output_header(path: Path) -> None:
    if path.exists():
        return
    fieldnames = [
        "recorded_at_utc",
        "attacker_input_name",
        "attacker_matched_name",
        "attacker_id",
        "defender_input_name",
        "defender_matched_name",
        "defender_id",
        "attacker_goes_first",
        "attack_name_input",
        "attack_name_matched",
        "attack_slot",
        "attack_type",
        "attack_element",
        "attack_ap",
        "attack_accuracy",
        "observed_damage",
        "attacker_hp",
        "attacker_spd",
        "attacker_ea",
        "attacker_pa",
        "attacker_ed",
        "attacker_pd",
        "defender_hp",
        "defender_spd",
        "defender_ea",
        "defender_pa",
        "defender_ed",
        "defender_pd",
        "notes",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=fieldnames).writeheader()


def append_sample(args: argparse.Namespace) -> dict:
    miscrits_rows = load_rows(MISCRITS_CSV)
    attacks_rows = load_rows(ATTACKS_CSV)
    medians = load_stat_medians(RANGES_CSV)

    attacker = resolve_miscrit(args.attacker, miscrits_rows, medians)
    defender = None
    defender_unknown = (args.defender or "").strip().lower() in {"unknown", "?", "enemy", "hidden"}
    if not defender_unknown:
        defender = resolve_miscrit(args.defender, miscrits_rows, medians)
    attack = resolve_attack(attacks_rows, attacker.miscrit_id, args.attack)

    record = {
        "recorded_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "attacker_input_name": args.attacker,
        "attacker_matched_name": attacker.matched_name,
        "attacker_id": attacker.miscrit_id,
        "defender_input_name": args.defender,
        "defender_matched_name": "" if defender_unknown else defender.matched_name,
        "defender_id": "" if defender_unknown else defender.miscrit_id,
        "attacker_goes_first": bool(args.attacker_first),
        "attack_name_input": args.attack,
        "attack_name_matched": attack["name"],
        "attack_slot": int(float(attack["ability_slot"])),
        "attack_type": attack.get("type", ""),
        "attack_element": attack.get("element", ""),
        "attack_ap": float(attack.get("ap") or 0),
        "attack_accuracy": float(attack.get("accuracy") or 100),
        "observed_damage": float(args.damage),
        "attacker_hp": attacker.stats_numeric["hp"],
        "attacker_spd": attacker.stats_numeric["spd"],
        "attacker_ea": attacker.stats_numeric["ea"],
        "attacker_pa": attacker.stats_numeric["pa"],
        "attacker_ed": attacker.stats_numeric["ed"],
        "attacker_pd": attacker.stats_numeric["pd"],
        "defender_hp": "" if defender_unknown else defender.stats_numeric["hp"],
        "defender_spd": "" if defender_unknown else defender.stats_numeric["spd"],
        "defender_ea": "" if defender_unknown else defender.stats_numeric["ea"],
        "defender_pa": "" if defender_unknown else defender.stats_numeric["pa"],
        "defender_ed": "" if defender_unknown else defender.stats_numeric["ed"],
        "defender_pd": "" if defender_unknown else defender.stats_numeric["pd"],
        "notes": args.notes or "",
    }

    ensure_output_header(OUT_CSV)
    with OUT_CSV.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(record.keys()))
        writer.writerow(record)
    return record


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Log one observed damage sample for miscrits.")
    p.add_argument("--attacker", required=True, help="Attacker miscrit name (any evolution name)")
    p.add_argument("--defender", required=True, help="Defender miscrit name, or 'unknown' if hidden in battle")
    p.add_argument("--attack", required=True, help="Attack name used by attacker")
    p.add_argument("--damage", required=True, type=float, help="Observed damage dealt")
    p.add_argument("--attacker-first", action="store_true", help="Set if attacker acted first in turn order")
    p.add_argument("--notes", default="", help="Optional context (crit, resist, buffs, etc.)")
    return p


def main() -> None:
    args = build_parser().parse_args()
    record = append_sample(args)
    print("Recorded sample:")
    print(record)


if __name__ == "__main__":
    main()
