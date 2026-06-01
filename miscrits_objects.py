from __future__ import annotations

import ast
import csv
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

MISCRIT_SECOND_ELEMENT_MAGIC = "__none__"
ELEMENT_TOKENS = ("Lightning", "Nature", "Water", "Earth", "Fire", "Wind")


def _none_if_empty(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    v = value.strip()
    return v if v != "" else None


def _to_int(value: Optional[str]) -> Optional[int]:
    v = _none_if_empty(value)
    if v is None:
        return None
    try:
        return int(float(v))
    except ValueError:
        return None


def _to_float(value: Optional[str]) -> Optional[float]:
    v = _none_if_empty(value)
    if v is None:
        return None
    try:
        return float(v)
    except ValueError:
        return None


def _to_bool(value: Optional[str]) -> Optional[bool]:
    v = _none_if_empty(value)
    if v is None:
        return None
    low = v.lower()
    if low in {"true", "1", "yes"}:
        return True
    if low in {"false", "0", "no"}:
        return False
    return None


def _to_list(value: Optional[str]) -> Optional[List[str]]:
    v = _none_if_empty(value)
    if v is None:
        return None
    try:
        parsed = ast.literal_eval(v)
    except (SyntaxError, ValueError):
        return None
    if isinstance(parsed, list):
        return [str(x) for x in parsed]
    return None


def _split_combined_element(raw: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    value = _none_if_empty(raw)
    if value is None:
        return None, None

    compact = "".join(ch for ch in value if ch.isalpha())
    if compact == "":
        return None, None

    compact_low = compact.lower()
    token_map = {t.lower(): t for t in ELEMENT_TOKENS}
    for first in ELEMENT_TOKENS:
        first_low = first.lower()
        if not compact_low.startswith(first_low):
            continue
        suffix_low = compact_low[len(first_low) :]
        if suffix_low == "":
            return token_map[first_low], None
        second = token_map.get(suffix_low)
        if second is not None:
            return token_map[first_low], second

    return compact.capitalize(), None


@dataclass
class Effect:
    creature: Optional[str]
    creature_id: Optional[int]
    ability_slot: Optional[int]
    ability_id: Optional[int]
    effect_type: Optional[str]
    effect_accuracy: Optional[int]
    effect_turns: Optional[int]
    effect_keys: Optional[List[str]]
    effect_element: Optional[str]
    effect_true_dmg: Optional[bool]
    effect_immunity: Optional[str]
    effect_target: Optional[str]
    amount_hp_healed_self: Optional[int]
    amount_hp_healed_foe: Optional[int]
    amount_dot_ap: Optional[int]
    additional_attack_ap: Optional[int]
    amount_block_provided: Optional[int]
    amount_barbed_stacks: Optional[int]
    amount_bot_self: Optional[int]
    amount_bot_foe: Optional[int]
    amount_buff_self: Optional[int]
    amount_buff_foe: Optional[int]


@dataclass
class Ability:
    creature: Optional[str]
    creature_id: Optional[int]
    ability_slot: Optional[int]
    ability_id: Optional[int]
    name: Optional[str]
    type: Optional[str]
    element: Optional[str]
    ap: Optional[float]
    accuracy: Optional[float]
    cooldown: Optional[float]
    max_uses: Optional[float]
    turns: Optional[float]
    times: Optional[float]
    target: Optional[str]
    true_dmg: Optional[int]
    immunity: Optional[str]
    desc: Optional[str]
    enchant_desc: Optional[str]
    enchant: Optional[str]
    keys: Optional[str]
    additional: Optional[str]
    buff_elemental_attack_self: Optional[float]
    buff_physical_attack_self: Optional[float]
    buff_elemental_defense_self: Optional[float]
    buff_physical_defense_self: Optional[float]
    buff_speed_self: Optional[float]
    buff_accuracy_self: Optional[float]
    buff_elemental_attack_foe: Optional[float]
    buff_physical_attack_foe: Optional[float]
    buff_elemental_defense_foe: Optional[float]
    buff_physical_defense_foe: Optional[float]
    buff_speed_foe: Optional[float]
    buff_accuracy_foe: Optional[float]
    effects: List[Effect] = field(default_factory=list)


@dataclass
class Miscrit:
    miscrit_id: int
    name: str
    element_1: Optional[str]
    element_2: str
    rarity: Optional[str]
    hp: Optional[int]
    spd: Optional[int]
    ea: Optional[int]
    pa: Optional[int]
    ed: Optional[int]
    pd: Optional[int]
    all_names: Optional[List[str]] = None
    name_1: Optional[str] = None
    name_2: Optional[str] = None
    name_3: Optional[str] = None
    name_4: Optional[str] = None
    abilities: List[Ability] = field(default_factory=list)
    ability_ids: List[int] = field(default_factory=list)

    @property
    def element(self) -> Optional[str]:
        # Backward-compatible alias: legacy code can still read primary element as .element.
        return self.element_1

    def __call__(self) -> Dict[str, Union[str, int, None, List[Ability]]]:
        """Convenience callable view."""
        return {
            "id": self.miscrit_id,
            "name": self.name,
            "element": self.element_1,
            "element_1": self.element_1,
            "element_2": self.element_2,
            "rarity": self.rarity,
            "hp": self.hp,
            "spd": self.spd,
            "ea": self.ea,
            "pa": self.pa,
            "ed": self.ed,
            "pd": self.pd,
            "all_names": self.all_names,
            "name_1": self.name_1,
            "name_2": self.name_2,
            "name_3": self.name_3,
            "name_4": self.name_4,
            "ability_ids": self.ability_ids,
            "abilities": self.abilities,
        }


class MiscritRepository:
    """Loads Miscrits, attacks, and effects CSV files into linked objects."""

    def __init__(self, miscrits_csv: Union[str, Path], attacks_csv: Union[str, Path], effects_csv: Union[str, Path]):
        self._miscrits_csv = Path(miscrits_csv)
        self._attacks_csv = Path(attacks_csv)
        self._effects_csv = Path(effects_csv)

        self.by_id: Dict[int, Miscrit] = {}
        self.by_name: Dict[str, Miscrit] = {}

    def load(self) -> "MiscritRepository":
        self._load_miscrits()
        ability_index = self._load_attacks()
        self._load_effects(ability_index)
        self._finalize_sorting()
        return self

    def _load_miscrits(self) -> None:
        with self._miscrits_csv.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                mid = _to_int(row.get("id"))
                name = _none_if_empty(row.get("name"))
                if mid is None or name is None:
                    continue

                element_1 = _none_if_empty(row.get("element_1"))
                element_2 = _none_if_empty(row.get("element_2"))
                if element_1 is None and element_2 is None:
                    element_1, element_2 = _split_combined_element(row.get("element"))
                if element_2 is None:
                    element_2 = MISCRIT_SECOND_ELEMENT_MAGIC

                m = Miscrit(
                    miscrit_id=mid,
                    name=name,
                    element_1=element_1,
                    element_2=element_2,
                    rarity=_none_if_empty(row.get("rarity")),
                    hp=_to_int(row.get("hp")),
                    spd=_to_int(row.get("spd")),
                    ea=_to_int(row.get("ea")),
                    pa=_to_int(row.get("pa")),
                    ed=_to_int(row.get("ed")),
                    pd=_to_int(row.get("pd")),
                    all_names=_to_list(row.get("all_names")),
                    name_1=_none_if_empty(row.get("name_1")),
                    name_2=_none_if_empty(row.get("name_2")),
                    name_3=_none_if_empty(row.get("name_3")),
                    name_4=_none_if_empty(row.get("name_4")),
                )
                self.by_id[mid] = m
                self.by_name[name.lower()] = m

    def _load_attacks(self) -> Dict[Tuple[Optional[int], Optional[int], Optional[int]], Ability]:
        ability_index: Dict[Tuple[Optional[int], Optional[int], Optional[int]], Ability] = {}
        with self._attacks_csv.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                creature_id = _to_int(row.get("creature_id"))
                slot = _to_int(row.get("ability_slot"))
                ability_id = _to_int(row.get("id"))

                a = Ability(
                    creature=_none_if_empty(row.get("creature")),
                    creature_id=creature_id,
                    ability_slot=slot,
                    ability_id=ability_id,
                    name=_none_if_empty(row.get("name")),
                    type=_none_if_empty(row.get("type")),
                    element=_none_if_empty(row.get("element")),
                    ap=_to_float(row.get("ap")),
                    accuracy=_to_float(row.get("accuracy")),
                    cooldown=_to_float(row.get("cooldown")),
                    max_uses=_to_float(row.get("max_uses")),
                    turns=_to_float(row.get("turns")),
                    times=_to_float(row.get("times")),
                    target=_none_if_empty(row.get("target")),
                    true_dmg=_to_int(row.get("true_dmg")),
                    immunity=_none_if_empty(row.get("immunity")),
                    desc=_none_if_empty(row.get("desc")),
                    enchant_desc=_none_if_empty(row.get("enchant_desc")),
                    enchant=_none_if_empty(row.get("enchant")),
                    keys=_none_if_empty(row.get("keys")),
                    additional=_none_if_empty(row.get("additional")),
                    buff_elemental_attack_self=_to_float(row.get("buff_elemental_attack_self")),
                    buff_physical_attack_self=_to_float(row.get("buff_physical_attack_self")),
                    buff_elemental_defense_self=_to_float(row.get("buff_elemental_defense_self")),
                    buff_physical_defense_self=_to_float(row.get("buff_physical_defense_self")),
                    buff_speed_self=_to_float(row.get("buff_speed_self")),
                    buff_accuracy_self=_to_float(row.get("buff_accuracy_self")),
                    buff_elemental_attack_foe=_to_float(row.get("buff_elemental_attack_foe")),
                    buff_physical_attack_foe=_to_float(row.get("buff_physical_attack_foe")),
                    buff_elemental_defense_foe=_to_float(row.get("buff_elemental_defense_foe")),
                    buff_physical_defense_foe=_to_float(row.get("buff_physical_defense_foe")),
                    buff_speed_foe=_to_float(row.get("buff_speed_foe")),
                    buff_accuracy_foe=_to_float(row.get("buff_accuracy_foe")),
                )

                if creature_id in self.by_id:
                    self.by_id[creature_id].abilities.append(a)

                key = (creature_id, slot, ability_id)
                ability_index[key] = a

        return ability_index

    def _load_effects(self, ability_index: Dict[Tuple[Optional[int], Optional[int], Optional[int]], Ability]) -> None:
        with self._effects_csv.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                creature_id = _to_int(row.get("creature_id"))
                slot = _to_int(row.get("ability_slot"))
                ability_id = _to_int(row.get("id"))

                e = Effect(
                    creature=_none_if_empty(row.get("creature")),
                    creature_id=creature_id,
                    ability_slot=slot,
                    ability_id=ability_id,
                    effect_type=_none_if_empty(row.get("effect_type")),
                    effect_accuracy=_to_int(row.get("effect_accuracy")),
                    effect_turns=_to_int(row.get("effect_turns_resolved")),
                    effect_keys=_to_list(row.get("effect_keys")),
                    effect_element=_none_if_empty(row.get("effect_element")),
                    effect_true_dmg=_to_bool(row.get("effect_true_dmg")),
                    effect_immunity=_none_if_empty(row.get("effect_immunity")),
                    effect_target=_none_if_empty(row.get("effect_target")),
                    amount_hp_healed_self=_to_int(row.get("amount_hp_healed_self")),
                    amount_hp_healed_foe=_to_int(row.get("amount_hp_healed_foe")),
                    amount_dot_ap=_to_int(row.get("amount_dot_ap")),
                    additional_attack_ap=_to_int(row.get("additional_attack_ap")),
                    amount_block_provided=_to_int(row.get("amount_block_provided")),
                    amount_barbed_stacks=_to_int(row.get("amount_barbed_stacks")),
                    amount_bot_self=_to_int(row.get("amount_bot_self")),
                    amount_bot_foe=_to_int(row.get("amount_bot_foe")),
                    amount_buff_self=_to_int(row.get("amount_buff_self")),
                    amount_buff_foe=_to_int(row.get("amount_buff_foe")),
                )

                key = (creature_id, slot, ability_id)
                ability = ability_index.get(key)
                if ability is not None:
                    ability.effects.append(e)

    def _finalize_sorting(self) -> None:
        for m in self.by_id.values():
            m.abilities.sort(key=lambda a: (a.ability_slot if a.ability_slot is not None else 999, a.ability_id if a.ability_id is not None else 99999))
            m.ability_ids = [a.ability_id for a in m.abilities if a.ability_id is not None]
            for a in m.abilities:
                a.effects.sort(key=lambda e: (e.effect_type or ""))

    def get(self, key: Union[int, str]) -> Optional[Miscrit]:
        if isinstance(key, int):
            return self.by_id.get(key)
        return self.by_name.get(str(key).lower())

    def __call__(self, key: Union[int, str]) -> Optional[Miscrit]:
        return self.get(key)

    def all(self) -> List[Miscrit]:
        return sorted(self.by_id.values(), key=lambda m: m.miscrit_id)


RARITY_POINTS: Dict[str, int] = {
    "common": 1,
    "rare": 2,
    "epic": 3,
    "exotic": 4,
    "legendary": 5,
}


def rarity_to_points(rarity: Optional[str]) -> Optional[int]:
    if rarity is None:
        return None
    return RARITY_POINTS.get(rarity.strip().lower())


def _score_compositions(pack_size: int, pack_points: int, min_score: int = 1, max_score: int = 5) -> List[Tuple[int, ...]]:
    out: List[Tuple[int, ...]] = []

    def rec(prefix: List[int], remaining_slots: int, remaining_points: int, low: int) -> None:
        if remaining_slots == 0:
            if remaining_points == 0:
                out.append(tuple(prefix))
            return

        for score in range(low, max_score + 1):
            next_points = remaining_points - score
            if next_points < 0:
                break
            if next_points < (remaining_slots - 1) * min_score:
                continue
            if next_points > (remaining_slots - 1) * max_score:
                continue
            prefix.append(score)
            rec(prefix, remaining_slots - 1, next_points, score)
            prefix.pop()

    rec([], pack_size, pack_points, min_score)
    return out


def get_random_miscrit_packs(
    repo: MiscritRepository,
    num_packs: int = 2,
    pack_size: int = 4,
    pack_points: int = 12,
    seed: Optional[int] = None,
) -> List[List[Miscrit]]:
    rng = random.Random(seed)
    score_buckets: Dict[int, List[Miscrit]] = {k: [] for k in range(1, 6)}

    for m in repo.all():
        points = rarity_to_points(m.rarity)
        if points is not None:
            score_buckets[points].append(m)

    for bucket in score_buckets.values():
        rng.shuffle(bucket)

    compositions = _score_compositions(pack_size=pack_size, pack_points=pack_points, min_score=1, max_score=5)
    if not compositions:
        raise ValueError("No valid score compositions for requested pack constraints.")

    packs: List[List[Miscrit]] = []
    for _ in range(num_packs):
        feasible: List[Tuple[int, ...]] = []
        for comp in compositions:
            needed: Dict[int, int] = {}
            for s in comp:
                needed[s] = needed.get(s, 0) + 1
            if all(len(score_buckets[s]) >= cnt for s, cnt in needed.items()):
                feasible.append(comp)

        if not feasible:
            raise ValueError("Not enough remaining miscrits to satisfy pack constraints.")

        comp = rng.choice(feasible)
        picked: List[Miscrit] = []
        for s in comp:
            picked.append(score_buckets[s].pop())
        rng.shuffle(picked)
        packs.append(picked)

    return packs




def _compact_dataclass_fields(obj, exclude: Optional[set] = None) -> Dict[str, object]:
    exclude = exclude or set()
    out: Dict[str, object] = {}
    for k, v in vars(obj).items():
        if k in exclude:
            continue
        if v is None:
            continue
        if isinstance(v, str) and v.strip() == "":
            continue
        if isinstance(v, list) and len(v) == 0:
            continue
        if isinstance(v, bool) and v is False:
            continue
        out[k] = v
    return out

def load_default_repository(base_dir: Union[str, Path] = ".") -> MiscritRepository:
    base = Path(base_dir)
    return MiscritRepository(
        miscrits_csv=base / "miscrits_miscrits.csv",
        attacks_csv=base / "miscrits_attacks.csv",
        effects_csv=base / "miscrits_effects.csv",
    ).load()


def load_abilities_csv(attacks_csv: Union[str, Path] = "miscrits_attacks.csv") -> List[Ability]:
    """
    Public helper: load abilities directly from attacks CSV without loading
    miscrits/effects repository links.
    """
    path = Path(attacks_csv)
    abilities: List[Ability] = []

    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            abilities.append(
                Ability(
                    creature=_none_if_empty(row.get("creature")),
                    creature_id=_to_int(row.get("creature_id")),
                    ability_slot=_to_int(row.get("ability_slot")),
                    ability_id=_to_int(row.get("id")),
                    name=_none_if_empty(row.get("name")),
                    type=_none_if_empty(row.get("type")),
                    element=_none_if_empty(row.get("element")),
                    ap=_to_float(row.get("ap")),
                    accuracy=_to_float(row.get("accuracy")),
                    cooldown=_to_float(row.get("cooldown")),
                    max_uses=_to_float(row.get("max_uses")),
                    turns=_to_float(row.get("turns")),
                    times=_to_float(row.get("times")),
                    target=_none_if_empty(row.get("target")),
                    true_dmg=_to_int(row.get("true_dmg")),
                    immunity=_none_if_empty(row.get("immunity")),
                    desc=_none_if_empty(row.get("desc")),
                    enchant_desc=_none_if_empty(row.get("enchant_desc")),
                    enchant=_none_if_empty(row.get("enchant")),
                    keys=_none_if_empty(row.get("keys")),
                    additional=_none_if_empty(row.get("additional")),
                    buff_elemental_attack_self=_to_float(row.get("buff_elemental_attack_self")),
                    buff_physical_attack_self=_to_float(row.get("buff_physical_attack_self")),
                    buff_elemental_defense_self=_to_float(row.get("buff_elemental_defense_self")),
                    buff_physical_defense_self=_to_float(row.get("buff_physical_defense_self")),
                    buff_speed_self=_to_float(row.get("buff_speed_self")),
                    buff_accuracy_self=_to_float(row.get("buff_accuracy_self")),
                    buff_elemental_attack_foe=_to_float(row.get("buff_elemental_attack_foe")),
                    buff_physical_attack_foe=_to_float(row.get("buff_physical_attack_foe")),
                    buff_elemental_defense_foe=_to_float(row.get("buff_elemental_defense_foe")),
                    buff_physical_defense_foe=_to_float(row.get("buff_physical_defense_foe")),
                    buff_speed_foe=_to_float(row.get("buff_speed_foe")),
                    buff_accuracy_foe=_to_float(row.get("buff_accuracy_foe")),
                    effects=[],
                )
            )

    return abilities




def initialize_game_state():
    pass


if __name__ == "__main__":
    # Quick check/example usage:
    #   python miscrits_objects.py
    repo = load_default_repository(".")
    print(f"Loaded miscrits: {len(repo.all())}")

    sample_name = "Voidotron"
    miscrit = repo(sample_name)

    if miscrit is None:
        print(f"Miscrit '{sample_name}' not found")
    else:
        print(f"\n{miscrit.name} (id={miscrit.miscrit_id}, rarity={miscrit.rarity}, element={miscrit.element})")
        print(
            "Stats:",
            f"HP={miscrit.hp} SPD={miscrit.spd} EA={miscrit.ea} PA={miscrit.pa} ED={miscrit.ed} PD={miscrit.pd}",
        )
        print(f"Abilities: {len(miscrit.abilities)}")

        for ability in miscrit.abilities:
            ability_view = _compact_dataclass_fields(
                ability,
                exclude={"effects", "creature", "creature_id"},
            )
            print(f"\n- Ability: {ability_view}")
            print(f"  Effects: {len(ability.effects)}")
            for effect in ability.effects:
                effect_view = _compact_dataclass_fields(
                    effect,
                    exclude={"creature", "creature_id", "ability_slot", "ability_id"},
                )
                print(f"    * {effect_view}")
