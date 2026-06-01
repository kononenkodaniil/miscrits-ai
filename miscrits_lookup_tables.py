from __future__ import annotations

import ast
import csv
from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Dict, List

import numpy as np

from miscrits_objects import (
    MISCRIT_SECOND_ELEMENT_MAGIC,
    MiscritRepository,
    load_abilities_csv,
    load_default_repository,
)


# Sentinel values for compact integer storage.
I8_MISSING = np.int8(-128)
I16_MISSING = np.int16(-32768)
EFFECT_KEY_ORDER = ("ea", "pa", "ed", "pd", "spd", "acc")
EFFECT_KEY_TO_BIT = {k: i for i, k in enumerate(EFFECT_KEY_ORDER)}


class ActionType(IntEnum):
    UNKNOWN = 0
    ATTACK = 1
    BUFF = 2
    NEGATE = 3
    POISON = 4
    CONFUSE = 5
    SLEEP = 6
    HEAL = 7
    DOT = 8
    CI = 9
    SI = 10
    BOT = 11
    BLOCK = 12
    HOT = 13
    PARALYZE = 14
    ANTIHEAL = 15
    BLEED = 16
    SPECIAL = 17
    CLEANSER = 18
    BARBED = 19
    DISEASE = 20
    FORCESWITCH = 21
    LIFESTEAL = 22
    SWITCHCURSE = 23
    # Effect-only tags.
    AI = 24
    PI = 25
    ETHEREAL = 26
    PURGE = 27
    STATS_CHAOS = 28
    STATS_PACIFIC = 29
    STATS_STEAL = 30
    SURPRISE = 31


# Backward-compatible aliases: use one underlying enum for both abilities and effects.
AbilityType = ActionType
EffectType = ActionType


class AbilityElement(IntEnum):
    UNKNOWN = 0
    NONE = 1
    FIRE = 2
    WATER = 3
    NATURE = 4
    EARTH = 5
    LIGHTNING = 6
    WIND = 7
    PHYSICAL = 8
    MISC = 9


class TargetType(IntEnum):
    UNKNOWN = 0
    NONE = 1
    SELF = 2
    ENEMY = 3
    BOTH = 4


class MiscritRarity(IntEnum):
    UNKNOWN = 0
    NONE = 1
    COMMON = 2
    RARE = 3
    EPIC = 4
    EXOTIC = 5
    LEGENDARY = 6


class AttackDamageKind(Enum):
    PHYSICAL = "physical"
    ELEMENTAL = "elemental"
    OTHER = "other"


@dataclass
class AbilityLookup:
    # Dense arrays indexed by ability_id for O(1) lookup (compact dtypes).
    exists: np.ndarray
    ap: np.ndarray
    accuracy: np.ndarray
    cooldown: np.ndarray
    max_uses: np.ndarray
    turns: np.ndarray
    times: np.ndarray
    true_dmg: np.ndarray
    target_code: np.ndarray
    type_code: np.ndarray
    element_code: np.ndarray
    buff_ea_self: np.ndarray
    buff_pa_self: np.ndarray
    buff_ed_self: np.ndarray
    buff_pd_self: np.ndarray
    buff_spd_self: np.ndarray
    buff_acc_self: np.ndarray
    buff_ea_foe: np.ndarray
    buff_pa_foe: np.ndarray
    buff_ed_foe: np.ndarray
    buff_pd_foe: np.ndarray
    buff_spd_foe: np.ndarray
    buff_acc_foe: np.ndarray
    name_by_id: np.ndarray | None


@dataclass
class EffectLookup:
    # CSR-style index by (creature_id, ability_slot):
    # effects for [cid,slot] are in [start_by_instance[cid,slot], end_by_instance[cid,slot]).
    start_by_instance: np.ndarray
    end_by_instance: np.ndarray

    # Flat effect arrays.
    creature_id: np.ndarray
    ability_slot: np.ndarray
    ability_id: np.ndarray
    type_code: np.ndarray
    element_code: np.ndarray
    target_code: np.ndarray
    keys_mask: np.ndarray
    accuracy: np.ndarray
    turns: np.ndarray
    true_dmg: np.ndarray
    hp_heal_self: np.ndarray
    hp_heal_foe: np.ndarray
    dot_ap: np.ndarray
    additional_attack_ap: np.ndarray
    block_amount: np.ndarray
    barbed_stacks: np.ndarray
    buff_ea_self: np.ndarray
    buff_pa_self: np.ndarray
    buff_ed_self: np.ndarray
    buff_pd_self: np.ndarray
    buff_spd_self: np.ndarray
    buff_acc_self: np.ndarray
    buff_ea_foe: np.ndarray
    buff_pa_foe: np.ndarray
    buff_ed_foe: np.ndarray
    buff_pd_foe: np.ndarray
    buff_spd_foe: np.ndarray
    buff_acc_foe: np.ndarray

@dataclass
class MiscritLookup:
    # Dense arrays indexed by miscrit_id.
    exists: np.ndarray
    hp_tier: np.ndarray
    spd_tier: np.ndarray
    ea_tier: np.ndarray
    pa_tier: np.ndarray
    ed_tier: np.ndarray
    pd_tier: np.ndarray
    hp: np.ndarray
    spd: np.ndarray
    ea: np.ndarray
    pa: np.ndarray
    ed: np.ndarray
    pd: np.ndarray
    rarity_code: np.ndarray
    element_1_code: np.ndarray
    element_2_code: np.ndarray

    # CSR-like mapping: attacks for mid are in [attack_start[mid], attack_end[mid]).
    attack_start: np.ndarray
    attack_end: np.ndarray
    attack_ids_flat: np.ndarray

    name_by_id: np.ndarray | None


@dataclass
class LookupTables:
    repo: MiscritRepository
    miscrits: MiscritLookup
    abilities: AbilityLookup
    effects: EffectLookup

    @classmethod
    def initialize(
        cls,
        base_dir: str = ".",
        *,
        attacks_csv: str = "miscrits_attacks.csv",
        effects_csv: str = "miscrits_effects.csv",
        stat_ranges_csv: str = "stat_tier_numeric_ranges.csv",
        include_debug_strings: bool = False,
    ) -> "LookupTables":
        repo = load_default_repository(base_dir)
        miscrits = build_miscrit_lookup(
            repo=repo,
            include_debug_strings=include_debug_strings,
            stat_ranges_csv=stat_ranges_csv,
        )
        abilities = build_ability_lookup(
            attacks_csv=attacks_csv,
            include_debug_strings=include_debug_strings,
        )
        effects = build_effect_lookup(
            effects_csv=effects_csv,
            include_debug_strings=include_debug_strings,
        )
        return cls(repo=repo, miscrits=miscrits, abilities=abilities, effects=effects)

ABILITY_TYPE_BY_LABEL = {
    "attack": AbilityType.ATTACK,
    "buff": AbilityType.BUFF,
    "negate": AbilityType.NEGATE,
    "poison": AbilityType.POISON,
    "confuse": AbilityType.CONFUSE,
    "sleep": AbilityType.SLEEP,
    "heal": AbilityType.HEAL,
    "dot": AbilityType.DOT,
    "ci": AbilityType.CI,
    "si": AbilityType.SI,
    "bot": AbilityType.BOT,
    "block": AbilityType.BLOCK,
    "hot": AbilityType.HOT,
    "paralyze": AbilityType.PARALYZE,
    "antiheal": AbilityType.ANTIHEAL,
    "bleed": AbilityType.BLEED,
    "special": AbilityType.SPECIAL,
    "cleanser": AbilityType.CLEANSER,
    "barbed": AbilityType.BARBED,
    "disease": AbilityType.DISEASE,
    "forceswitch": AbilityType.FORCESWITCH,
    "lifesteal": AbilityType.LIFESTEAL,
    "switchcurse": AbilityType.SWITCHCURSE,
}

EFFECT_TYPE_BY_LABEL = {
    "attack": EffectType.ATTACK,
    "ai": EffectType.AI,
    "antiheal": EffectType.ANTIHEAL,
    "barbed": EffectType.BARBED,
    "bleed": EffectType.BLEED,
    "block": EffectType.BLOCK,
    "bot": EffectType.BOT,
    "buff": EffectType.BUFF,
    "ci": EffectType.CI,
    "cleanser": EffectType.CLEANSER,
    "confuse": EffectType.CONFUSE,
    "disease": EffectType.DISEASE,
    "dot": EffectType.DOT,
    "ethereal": EffectType.ETHEREAL,
    "forceswitch": EffectType.FORCESWITCH,
    "heal": EffectType.HEAL,
    "hot": EffectType.HOT,
    "lifesteal": EffectType.LIFESTEAL,
    "paralyze": EffectType.PARALYZE,
    "pi": EffectType.PI,
    "poison": EffectType.POISON,
    "purge": EffectType.PURGE,
    "si": EffectType.SI,
    "sleep": EffectType.SLEEP,
    "statsteal": EffectType.STATS_STEAL,
    "statschaos": EffectType.STATS_CHAOS,
    "statspacific": EffectType.STATS_PACIFIC,
    "surprise": EffectType.SURPRISE,
    "switchcurse": EffectType.SWITCHCURSE,
}

ABILITY_ELEMENT_BY_LABEL = {
    "": AbilityElement.NONE,
    "fire": AbilityElement.FIRE,
    "water": AbilityElement.WATER,
    "nature": AbilityElement.NATURE,
    "earth": AbilityElement.EARTH,
    "lightning": AbilityElement.LIGHTNING,
    "wind": AbilityElement.WIND,
    "physical": AbilityElement.PHYSICAL,
    "misc": AbilityElement.MISC,
}

TARGET_BY_LABEL = {
    "": TargetType.NONE,
    "self": TargetType.SELF,
    "enemy": TargetType.ENEMY,
    "both": TargetType.BOTH,
}

RARITY_BY_LABEL = {
    "": MiscritRarity.NONE,
    "common": MiscritRarity.COMMON,
    "rare": MiscritRarity.RARE,
    "epic": MiscritRarity.EPIC,
    "exotic": MiscritRarity.EXOTIC,
    "legendary": MiscritRarity.LEGENDARY,
}


def _norm_label(value: object) -> str:
    return str(value or "").strip().lower()


def _ability_type_code(value: object) -> np.uint8:
    return np.uint8(int(ABILITY_TYPE_BY_LABEL.get(_norm_label(value), AbilityType.UNKNOWN)))


def _effect_type_code(value: object) -> np.uint8:
    return np.uint8(int(EFFECT_TYPE_BY_LABEL.get(_norm_label(value), EffectType.UNKNOWN)))


def _ability_element_code(value: object) -> np.uint8:
    return np.uint8(int(ABILITY_ELEMENT_BY_LABEL.get(_norm_label(value), AbilityElement.UNKNOWN)))


def _target_code(value: object) -> np.uint8:
    return np.uint8(int(TARGET_BY_LABEL.get(_norm_label(value), TargetType.UNKNOWN)))


def _rarity_code(value: object) -> np.uint8:
    return np.uint8(int(RARITY_BY_LABEL.get(_norm_label(value), MiscritRarity.UNKNOWN)))


def _parse_ability_keys(raw: object) -> List[str]:
    if raw is None:
        return []
    s = str(raw).strip()
    if not s:
        return []
    try:
        parsed = ast.literal_eval(s)
    except Exception:
        return []
    if not isinstance(parsed, list):
        return []
    out: List[str] = []
    for item in parsed:
        k = str(item).strip().lower()
        if k in EFFECT_KEY_TO_BIT:
            out.append(k)
    return out


def _to_i16(value: float | int | None, default: np.int16 = I16_MISSING) -> np.int16:
    if value is None:
        return default
    v = int(round(float(value)))
    lo, hi = np.iinfo(np.int16).min, np.iinfo(np.int16).max
    if v < lo:
        v = lo
    if v > hi:
        v = hi
    return np.int16(v)


def _to_i8(value: float | int | None, default: np.int8 = I8_MISSING) -> np.int8:
    if value is None:
        return default
    v = int(round(float(value)))
    lo, hi = np.iinfo(np.int8).min, np.iinfo(np.int8).max
    if v < lo:
        v = lo
    if v > hi:
        v = hi
    return np.int8(v)


def ability_type_from_code(ability_lookup: AbilityLookup, type_code: int) -> AbilityType:
    try:
        return AbilityType(int(type_code))
    except ValueError:
        return AbilityType.UNKNOWN


def ability_element_from_code(ability_lookup: AbilityLookup, element_code: int) -> AbilityElement:
    try:
        return AbilityElement(int(element_code))
    except ValueError:
        return AbilityElement.UNKNOWN


def ability_type_for_id(ability_lookup: AbilityLookup, ability_id: int) -> AbilityType:
    return ability_type_from_code(ability_lookup, int(ability_lookup.type_code[ability_id]))


def ability_element_for_id(ability_lookup: AbilityLookup, ability_id: int) -> AbilityElement:
    return ability_element_from_code(ability_lookup, int(ability_lookup.element_code[ability_id]))


def target_type_from_code(target_code: int) -> TargetType:
    try:
        return TargetType(int(target_code))
    except ValueError:
        return TargetType.UNKNOWN


def ability_target_for_id(ability_lookup: AbilityLookup, ability_id: int) -> TargetType:
    return target_type_from_code(int(ability_lookup.target_code[ability_id]))


def attack_element_for_id(ability_lookup: AbilityLookup, ability_id: int) -> AbilityElement:
    # Attack element is sourced directly from attacks CSV "element" column.
    # PHYSICAL is treated as an element value too.
    return ability_element_for_id(ability_lookup, ability_id)


def attack_damage_kind_for_id(ability_lookup: AbilityLookup, ability_id: int) -> AttackDamageKind:
    ability_type = ability_type_for_id(ability_lookup, ability_id)
    if ability_type != AbilityType.ATTACK:
        return AttackDamageKind.OTHER

    ability_element = ability_element_for_id(ability_lookup, ability_id)
    if ability_element == AbilityElement.PHYSICAL:
        return AttackDamageKind.PHYSICAL
    if ability_element in {
        AbilityElement.FIRE,
        AbilityElement.WATER,
        AbilityElement.NATURE,
        AbilityElement.EARTH,
        AbilityElement.LIGHTNING,
        AbilityElement.WIND,
    }:
        return AttackDamageKind.ELEMENTAL
    return AttackDamageKind.OTHER


def is_elemental_attack(ability_lookup: AbilityLookup, ability_id: int) -> bool:
    return attack_damage_kind_for_id(ability_lookup, ability_id) == AttackDamageKind.ELEMENTAL


def is_physical_attack(ability_lookup: AbilityLookup, ability_id: int) -> bool:
    return attack_damage_kind_for_id(ability_lookup, ability_id) == AttackDamageKind.PHYSICAL


def attack_kind_and_element_for_id(
    ability_lookup: AbilityLookup,
    ability_id: int,
) -> tuple[AttackDamageKind, AbilityElement | None]:
    """
    Return attack damage kind and resolved element in one call.
    Element is only returned for elemental attacks.
    """
    kind = attack_damage_kind_for_id(ability_lookup, ability_id)
    if kind == AttackDamageKind.ELEMENTAL:
        return kind, ability_element_for_id(ability_lookup, ability_id)
    return kind, None


def effect_type_from_code(effect_lookup: EffectLookup, type_code: int) -> EffectType:
    try:
        return EffectType(int(type_code))
    except ValueError:
        return EffectType.UNKNOWN


def effect_type_for_effect_id(effect_lookup: EffectLookup, effect_id: int) -> EffectType:
    return effect_type_from_code(effect_lookup, int(effect_lookup.type_code[effect_id]))


def effect_element_from_code(effect_lookup: EffectLookup, element_code: int) -> AbilityElement:
    try:
        return AbilityElement(int(element_code))
    except ValueError:
        return AbilityElement.UNKNOWN


def effect_target_for_effect_id(effect_lookup: EffectLookup, effect_id: int) -> TargetType:
    return target_type_from_code(int(effect_lookup.target_code[effect_id]))


def build_ability_lookup(attacks_csv: str = "miscrits_attacks.csv", include_debug_strings: bool = False) -> AbilityLookup:
    """
    Build data-oriented lookup arrays for abilities by ability_id.
    If multiple rows share the same id, first occurrence is used.
    """
    abilities = load_abilities_csv(attacks_csv)
    by_id = {}
    for ability in abilities:
        if ability.ability_id is None:
            continue
        if ability.ability_id not in by_id:
            by_id[ability.ability_id] = ability

    if not by_id:
        raise ValueError("No ability ids found in attacks CSV.")

    n = max(by_id.keys()) + 1

    exists = np.zeros(n, dtype=bool)
    # Compact ints with sentinels instead of float NaNs.
    ap = np.full(n, I16_MISSING, dtype=np.int16)
    accuracy = np.full(n, I16_MISSING, dtype=np.int16)
    cooldown = np.full(n, I8_MISSING, dtype=np.int8)
    max_uses = np.full(n, I8_MISSING, dtype=np.int8)
    turns = np.full(n, I8_MISSING, dtype=np.int8)
    times = np.full(n, I8_MISSING, dtype=np.int8)
    true_dmg = np.zeros(n, dtype=np.int16)
    target_code = np.full(n, np.uint8(int(TargetType.UNKNOWN)), dtype=np.uint8)
    type_code = np.full(n, np.uint8(int(AbilityType.UNKNOWN)), dtype=np.uint8)
    element_code = np.full(n, np.uint8(int(AbilityElement.UNKNOWN)), dtype=np.uint8)
    buff_ea_self = np.full(n, I16_MISSING, dtype=np.int16)
    buff_pa_self = np.full(n, I16_MISSING, dtype=np.int16)
    buff_ed_self = np.full(n, I16_MISSING, dtype=np.int16)
    buff_pd_self = np.full(n, I16_MISSING, dtype=np.int16)
    buff_spd_self = np.full(n, I16_MISSING, dtype=np.int16)
    buff_acc_self = np.full(n, I16_MISSING, dtype=np.int16)
    buff_ea_foe = np.full(n, I16_MISSING, dtype=np.int16)
    buff_pa_foe = np.full(n, I16_MISSING, dtype=np.int16)
    buff_ed_foe = np.full(n, I16_MISSING, dtype=np.int16)
    buff_pd_foe = np.full(n, I16_MISSING, dtype=np.int16)
    buff_spd_foe = np.full(n, I16_MISSING, dtype=np.int16)
    buff_acc_foe = np.full(n, I16_MISSING, dtype=np.int16)

    names = np.full(n, "", dtype=object) if include_debug_strings else None

    for ability_id, ability in by_id.items():
        exists[ability_id] = True
        ap[ability_id] = _to_i16(ability.ap)
        accuracy[ability_id] = _to_i16(ability.accuracy)
        cooldown[ability_id] = _to_i8(ability.cooldown)
        max_uses[ability_id] = _to_i8(ability.max_uses)
        turns[ability_id] = _to_i8(ability.turns)
        times[ability_id] = _to_i8(ability.times)
        true_dmg[ability_id] = 0 if ability.true_dmg is None else int(ability.true_dmg)
        target_code[ability_id] = _target_code(ability.target)
        type_code[ability_id] = _ability_type_code(ability.type)
        element_code[ability_id] = _ability_element_code(ability.element)
        buff_ea_self[ability_id] = _to_i16(ability.buff_elemental_attack_self)
        buff_pa_self[ability_id] = _to_i16(ability.buff_physical_attack_self)
        buff_ed_self[ability_id] = _to_i16(ability.buff_elemental_defense_self)
        buff_pd_self[ability_id] = _to_i16(ability.buff_physical_defense_self)
        buff_spd_self[ability_id] = _to_i16(ability.buff_speed_self)
        buff_acc_self[ability_id] = _to_i16(ability.buff_accuracy_self)
        buff_ea_foe[ability_id] = _to_i16(ability.buff_elemental_attack_foe)
        buff_pa_foe[ability_id] = _to_i16(ability.buff_physical_attack_foe)
        buff_ed_foe[ability_id] = _to_i16(ability.buff_elemental_defense_foe)
        buff_pd_foe[ability_id] = _to_i16(ability.buff_physical_defense_foe)
        buff_spd_foe[ability_id] = _to_i16(ability.buff_speed_foe)
        buff_acc_foe[ability_id] = _to_i16(ability.buff_accuracy_foe)

        if include_debug_strings and names is not None:
            names[ability_id] = ability.name or ""

    return AbilityLookup(
        exists=exists,
        ap=ap,
        accuracy=accuracy,
        cooldown=cooldown,
        max_uses=max_uses,
        turns=turns,
        times=times,
        true_dmg=true_dmg,
        target_code=target_code,
        type_code=type_code,
        element_code=element_code,
        buff_ea_self=buff_ea_self,
        buff_pa_self=buff_pa_self,
        buff_ed_self=buff_ed_self,
        buff_pd_self=buff_pd_self,
        buff_spd_self=buff_spd_self,
        buff_acc_self=buff_acc_self,
        buff_ea_foe=buff_ea_foe,
        buff_pa_foe=buff_pa_foe,
        buff_ed_foe=buff_ed_foe,
        buff_pd_foe=buff_pd_foe,
        buff_spd_foe=buff_spd_foe,
        buff_acc_foe=buff_acc_foe,
        name_by_id=names,
    )


def build_miscrit_attack_id_lookup(repo: MiscritRepository) -> Dict[int, np.ndarray]:
    """
    Map miscrit_id -> ordered ability_id array.
    Requires Miscrit.ability_ids to be populated.
    """
    lookup: Dict[int, np.ndarray] = {}
    for miscrit in repo.all():
        lookup[miscrit.miscrit_id] = np.array(miscrit.ability_ids, dtype=np.uint16)
    return lookup


def _load_stat_numeric_from_tiers(stat_ranges_csv: str = "stat_tier_numeric_ranges.csv") -> Dict[tuple[str, int], int]:
    out: Dict[tuple[str, int], int] = {}
    with open(stat_ranges_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            stat = str(row.get("stat") or "").strip().lower()
            tier_raw = row.get("tier")
            median_raw = row.get("median")
            if not stat or tier_raw is None or median_raw is None or str(median_raw).strip() == "":
                continue
            tier = int(float(tier_raw))
            median_val = int(round(float(median_raw)))
            out[(stat, tier)] = median_val
    return out


def _tier_or_numeric_to_value(raw: int | None, stat: str, tier_to_num: Dict[tuple[str, int], int]) -> int | None:
    if raw is None:
        return None
    # If raw looks like a tier and we have mapping, convert to numeric.
    if 1 <= int(raw) <= 5 and (stat, int(raw)) in tier_to_num:
        return tier_to_num[(stat, int(raw))]
    # Otherwise treat as already numeric.
    return int(raw)


def build_miscrit_lookup(
    repo: MiscritRepository,
    include_debug_strings: bool = False,
    stat_ranges_csv: str = "stat_tier_numeric_ranges.csv",
) -> MiscritLookup:
    all_miscrits = repo.all()
    if not all_miscrits:
        return MiscritLookup(
            exists=np.zeros(0, dtype=bool),
            hp_tier=np.zeros(0, dtype=np.int8),
            spd_tier=np.zeros(0, dtype=np.int8),
            ea_tier=np.zeros(0, dtype=np.int8),
            pa_tier=np.zeros(0, dtype=np.int8),
            ed_tier=np.zeros(0, dtype=np.int8),
            pd_tier=np.zeros(0, dtype=np.int8),
            hp=np.zeros(0, dtype=np.int16),
            spd=np.zeros(0, dtype=np.int16),
            ea=np.zeros(0, dtype=np.int16),
            pa=np.zeros(0, dtype=np.int16),
            ed=np.zeros(0, dtype=np.int16),
            pd=np.zeros(0, dtype=np.int16),
            rarity_code=np.zeros(0, dtype=np.uint8),
            element_1_code=np.zeros(0, dtype=np.uint8),
            element_2_code=np.zeros(0, dtype=np.uint8),
            attack_start=np.zeros(0, dtype=np.int32),
            attack_end=np.zeros(0, dtype=np.int32),
            attack_ids_flat=np.zeros(0, dtype=np.uint16),
            name_by_id=None,
        )

    n = max(m.miscrit_id for m in all_miscrits) + 1
    tier_to_num = _load_stat_numeric_from_tiers(stat_ranges_csv)
    exists = np.zeros(n, dtype=bool)
    hp_tier = np.full(n, I8_MISSING, dtype=np.int8)
    spd_tier = np.full(n, I8_MISSING, dtype=np.int8)
    ea_tier = np.full(n, I8_MISSING, dtype=np.int8)
    pa_tier = np.full(n, I8_MISSING, dtype=np.int8)
    ed_tier = np.full(n, I8_MISSING, dtype=np.int8)
    pd_tier = np.full(n, I8_MISSING, dtype=np.int8)
    hp = np.full(n, I16_MISSING, dtype=np.int16)
    spd = np.full(n, I16_MISSING, dtype=np.int16)
    ea = np.full(n, I16_MISSING, dtype=np.int16)
    pa = np.full(n, I16_MISSING, dtype=np.int16)
    ed = np.full(n, I16_MISSING, dtype=np.int16)
    pd = np.full(n, I16_MISSING, dtype=np.int16)
    attack_start = np.full(n, -1, dtype=np.int32)
    attack_end = np.full(n, -1, dtype=np.int32)

    names = np.full(n, "", dtype=object) if include_debug_strings else None
    rarity_code = np.full(n, np.uint8(int(MiscritRarity.UNKNOWN)), dtype=np.uint8)
    element_1_code = np.full(n, np.uint8(int(AbilityElement.UNKNOWN)), dtype=np.uint8)
    element_2_code = np.full(n, np.uint8(int(AbilityElement.UNKNOWN)), dtype=np.uint8)

    flat_ids: List[int] = []
    cursor = 0
    for m in all_miscrits:
        mid = m.miscrit_id
        exists[mid] = True
        if m.hp is not None and 1 <= int(m.hp) <= 5:
            hp_tier[mid] = np.int8(int(m.hp))
        if m.spd is not None and 1 <= int(m.spd) <= 5:
            spd_tier[mid] = np.int8(int(m.spd))
        if m.ea is not None and 1 <= int(m.ea) <= 5:
            ea_tier[mid] = np.int8(int(m.ea))
        if m.pa is not None and 1 <= int(m.pa) <= 5:
            pa_tier[mid] = np.int8(int(m.pa))
        if m.ed is not None and 1 <= int(m.ed) <= 5:
            ed_tier[mid] = np.int8(int(m.ed))
        if m.pd is not None and 1 <= int(m.pd) <= 5:
            pd_tier[mid] = np.int8(int(m.pd))
        hp[mid] = _to_i16(_tier_or_numeric_to_value(m.hp, "hp", tier_to_num))
        spd[mid] = _to_i16(_tier_or_numeric_to_value(m.spd, "spd", tier_to_num))
        ea[mid] = _to_i16(_tier_or_numeric_to_value(m.ea, "ea", tier_to_num))
        pa[mid] = _to_i16(_tier_or_numeric_to_value(m.pa, "pa", tier_to_num))
        ed[mid] = _to_i16(_tier_or_numeric_to_value(m.ed, "ed", tier_to_num))
        pd[mid] = _to_i16(_tier_or_numeric_to_value(m.pd, "pd", tier_to_num))
        rarity_code[mid] = _rarity_code(m.rarity)
        element_1_code[mid] = _ability_element_code(m.element_1)
        second_element = m.element_2 or MISCRIT_SECOND_ELEMENT_MAGIC
        if second_element == MISCRIT_SECOND_ELEMENT_MAGIC:
            element_2_code[mid] = np.uint8(int(AbilityElement.NONE))
        else:
            element_2_code[mid] = _ability_element_code(second_element)
        if include_debug_strings and names is not None:
            names[mid] = m.name

        ids = [aid for aid in m.ability_ids if aid is not None]
        if ids:
            attack_start[mid] = cursor
            flat_ids.extend(ids)
            cursor += len(ids)
            attack_end[mid] = cursor

    attack_ids_flat = np.array(flat_ids, dtype=np.uint16)

    return MiscritLookup(
        exists=exists,
        hp_tier=hp_tier,
        spd_tier=spd_tier,
        ea_tier=ea_tier,
        pa_tier=pa_tier,
        ed_tier=ed_tier,
        pd_tier=pd_tier,
        hp=hp,
        spd=spd,
        ea=ea,
        pa=pa,
        ed=ed,
        pd=pd,
        rarity_code=rarity_code,
        element_1_code=element_1_code,
        element_2_code=element_2_code,
        attack_start=attack_start,
        attack_end=attack_end,
        attack_ids_flat=attack_ids_flat,
        name_by_id=names,
    )


def _csv_num_to_i16(s: str | None, default: np.int16 = I16_MISSING) -> np.int16:
    if s is None:
        return default
    t = str(s).strip()
    if t == "":
        return default
    return _to_i16(float(t), default=default)


def _csv_num_to_i8(s: str | None, default: np.int8 = I8_MISSING) -> np.int8:
    if s is None:
        return default
    t = str(s).strip()
    if t == "":
        return default
    return _to_i8(float(t), default=default)


def build_effect_lookup(
    effects_csv: str = "miscrits_effects.csv",
    include_debug_strings: bool = False,
) -> EffectLookup:
    rows: List[dict] = []
    with open(effects_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            aid_raw = row.get("id")
            if aid_raw is None or str(aid_raw).strip() == "":
                continue
            aid = int(float(aid_raw))
            cid_raw = row.get("creature_id")
            slot_raw = row.get("ability_slot")
            if cid_raw is None or str(cid_raw).strip() == "":
                continue
            if slot_raw is None or str(slot_raw).strip() == "":
                continue
            cid = int(float(cid_raw))
            slot = int(float(slot_raw))
            row["_ability_id"] = aid
            row["_creature_id"] = cid
            row["_ability_slot"] = slot
            rows.append(row)

    if not rows:
        start = np.full((0, 0), -1, dtype=np.int32)
        end = np.full((0, 0), -1, dtype=np.int32)
        empty_i16 = np.zeros(0, dtype=np.int16)
        empty_u8 = np.zeros(0, dtype=np.uint8)
        return EffectLookup(
            start_by_instance=start,
            end_by_instance=end,
            creature_id=np.zeros(0, dtype=np.uint16),
            ability_slot=np.zeros(0, dtype=np.uint8),
            ability_id=np.zeros(0, dtype=np.uint16),
            type_code=empty_u8,
            element_code=empty_u8,
            target_code=empty_u8,
            keys_mask=empty_u8,
            accuracy=empty_i16,
            turns=np.zeros(0, dtype=np.int8),
            true_dmg=np.zeros(0, dtype=np.int8),
            hp_heal_self=empty_i16,
            hp_heal_foe=empty_i16,
            dot_ap=empty_i16,
            additional_attack_ap=empty_i16,
            block_amount=empty_i16,
            barbed_stacks=empty_i16,
            buff_ea_self=empty_i16,
            buff_pa_self=empty_i16,
            buff_ed_self=empty_i16,
            buff_pd_self=empty_i16,
            buff_spd_self=empty_i16,
            buff_acc_self=empty_i16,
            buff_ea_foe=empty_i16,
            buff_pa_foe=empty_i16,
            buff_ed_foe=empty_i16,
            buff_pd_foe=empty_i16,
            buff_spd_foe=empty_i16,
            buff_acc_foe=empty_i16,
        )

    rows.sort(key=lambda r: (int(r["_creature_id"]), int(r["_ability_slot"]), str(r.get("effect_type") or "")))
    max_cid = max(int(r["_creature_id"]) for r in rows)
    max_slot = max(int(r["_ability_slot"]) for r in rows)

    n = len(rows)
    creature_id = np.zeros(n, dtype=np.uint16)
    ability_slot = np.zeros(n, dtype=np.uint8)
    ability_id = np.zeros(n, dtype=np.uint16)
    accuracy = np.full(n, I16_MISSING, dtype=np.int16)
    turns = np.full(n, I8_MISSING, dtype=np.int8)
    true_dmg = np.zeros(n, dtype=np.int8)
    hp_heal_self = np.full(n, I16_MISSING, dtype=np.int16)
    hp_heal_foe = np.full(n, I16_MISSING, dtype=np.int16)
    dot_ap = np.full(n, I16_MISSING, dtype=np.int16)
    additional_attack_ap = np.full(n, I16_MISSING, dtype=np.int16)
    block_amount = np.full(n, I16_MISSING, dtype=np.int16)
    barbed_stacks = np.full(n, I16_MISSING, dtype=np.int16)
    buff_ea_self = np.full(n, I16_MISSING, dtype=np.int16)
    buff_pa_self = np.full(n, I16_MISSING, dtype=np.int16)
    buff_ed_self = np.full(n, I16_MISSING, dtype=np.int16)
    buff_pd_self = np.full(n, I16_MISSING, dtype=np.int16)
    buff_spd_self = np.full(n, I16_MISSING, dtype=np.int16)
    buff_acc_self = np.full(n, I16_MISSING, dtype=np.int16)
    buff_ea_foe = np.full(n, I16_MISSING, dtype=np.int16)
    buff_pa_foe = np.full(n, I16_MISSING, dtype=np.int16)
    buff_ed_foe = np.full(n, I16_MISSING, dtype=np.int16)
    buff_pd_foe = np.full(n, I16_MISSING, dtype=np.int16)
    buff_spd_foe = np.full(n, I16_MISSING, dtype=np.int16)
    buff_acc_foe = np.full(n, I16_MISSING, dtype=np.int16)
    type_code = np.full(n, np.uint8(int(EffectType.UNKNOWN)), dtype=np.uint8)
    element_code = np.full(n, np.uint8(int(AbilityElement.UNKNOWN)), dtype=np.uint8)
    target_code = np.full(n, np.uint8(int(TargetType.UNKNOWN)), dtype=np.uint8)
    keys_mask = np.zeros(n, dtype=np.uint8)

    for i, row in enumerate(rows):
        cid = int(row["_creature_id"])
        slot = int(row["_ability_slot"])
        aid = int(row["_ability_id"])
        creature_id[i] = np.uint16(cid)
        ability_slot[i] = np.uint8(slot)
        ability_id[i] = np.uint16(aid)
        accuracy[i] = _csv_num_to_i16(row.get("effect_accuracy"))
        turns[i] = _csv_num_to_i8(row.get("effect_turns_resolved"))
        true_dmg[i] = np.int8(1 if str(row.get("effect_true_dmg") or "").strip().lower() in {"1", "true", "yes"} else 0)

        hp_heal_self[i] = _csv_num_to_i16(row.get("amount_hp_healed_self"))
        hp_heal_foe[i] = _csv_num_to_i16(row.get("amount_hp_healed_foe"))
        dot_ap[i] = _csv_num_to_i16(row.get("amount_dot_ap"))
        additional_attack_ap[i] = _csv_num_to_i16(row.get("additional_attack_ap"))
        block_amount[i] = _csv_num_to_i16(row.get("amount_block_provided"))
        barbed_stacks[i] = _csv_num_to_i16(row.get("amount_barbed_stacks"))
        buff_ea_self[i] = _csv_num_to_i16(row.get("buff_elemental_attack_self"))
        buff_pa_self[i] = _csv_num_to_i16(row.get("buff_physical_attack_self"))
        buff_ed_self[i] = _csv_num_to_i16(row.get("buff_elemental_defense_self"))
        buff_pd_self[i] = _csv_num_to_i16(row.get("buff_physical_defense_self"))
        buff_spd_self[i] = _csv_num_to_i16(row.get("buff_speed_self"))
        buff_acc_self[i] = _csv_num_to_i16(row.get("buff_accuracy_self"))
        buff_ea_foe[i] = _csv_num_to_i16(row.get("buff_elemental_attack_foe"))
        buff_pa_foe[i] = _csv_num_to_i16(row.get("buff_physical_attack_foe"))
        buff_ed_foe[i] = _csv_num_to_i16(row.get("buff_elemental_defense_foe"))
        buff_pd_foe[i] = _csv_num_to_i16(row.get("buff_physical_defense_foe"))
        buff_spd_foe[i] = _csv_num_to_i16(row.get("buff_speed_foe"))
        buff_acc_foe[i] = _csv_num_to_i16(row.get("buff_accuracy_foe"))

        type_code[i] = _effect_type_code(row.get("effect_type"))
        element_code[i] = _ability_element_code(row.get("effect_element"))
        target_code[i] = _target_code(row.get("effect_target"))
        raw_keys = str(row.get("effect_keys") or "").strip()
        if raw_keys:
            try:
                parsed = ast.literal_eval(raw_keys)
                if isinstance(parsed, list):
                    mask = 0
                    for key in parsed:
                        k = str(key).strip().lower()
                        if k in EFFECT_KEY_TO_BIT:
                            mask |= (1 << EFFECT_KEY_TO_BIT[k])
                    keys_mask[i] = np.uint8(mask)
            except Exception:
                pass

    start = np.full((max_cid + 1, max_slot + 1), -1, dtype=np.int32)
    end = np.full((max_cid + 1, max_slot + 1), -1, dtype=np.int32)

    i = 0
    while i < n:
        cid = int(creature_id[i])
        slot = int(ability_slot[i])
        j = i + 1
        while j < n and int(creature_id[j]) == cid and int(ability_slot[j]) == slot:
            j += 1
        start[cid, slot] = i
        end[cid, slot] = j
        i = j

    return EffectLookup(
        start_by_instance=start,
        end_by_instance=end,
        creature_id=creature_id,
        ability_slot=ability_slot,
        ability_id=ability_id,
        type_code=type_code,
        element_code=element_code,
        target_code=target_code,
        keys_mask=keys_mask,
        accuracy=accuracy,
        turns=turns,
        true_dmg=true_dmg,
        hp_heal_self=hp_heal_self,
        hp_heal_foe=hp_heal_foe,
        dot_ap=dot_ap,
        additional_attack_ap=additional_attack_ap,
        block_amount=block_amount,
        barbed_stacks=barbed_stacks,
        buff_ea_self=buff_ea_self,
        buff_pa_self=buff_pa_self,
        buff_ed_self=buff_ed_self,
        buff_pd_self=buff_pd_self,
        buff_spd_self=buff_spd_self,
        buff_acc_self=buff_acc_self,
        buff_ea_foe=buff_ea_foe,
        buff_pa_foe=buff_pa_foe,
        buff_ed_foe=buff_ed_foe,
        buff_pd_foe=buff_pd_foe,
        buff_spd_foe=buff_spd_foe,
        buff_acc_foe=buff_acc_foe,
    )


def debug_print_lookups(
    miscrit_lookup: MiscritLookup,
    ability_lookup: AbilityLookup,
    effect_lookup: EffectLookup,
    rows: int = 10,
) -> None:
    print("\n=== DEBUG RAW: MISCRIT LOOKUP (first rows) ===")
    shown = 0
    for mid in range(len(miscrit_lookup.exists)):
        if not miscrit_lookup.exists[mid]:
            continue
        st = int(miscrit_lookup.attack_start[mid])
        en = int(miscrit_lookup.attack_end[mid])
        attack_count = 0 if st < 0 or en < 0 else (en - st)
        ability_ids = []
        if st >= 0 and en > st:
            ability_ids = miscrit_lookup.attack_ids_flat[st:en].tolist()
        print(
            f"mid={mid} rarity_code={int(miscrit_lookup.rarity_code[mid])} "
            f"element_1_code={int(miscrit_lookup.element_1_code[mid])} "
            f"element_2_code={int(miscrit_lookup.element_2_code[mid])} "
            f"hp_tier={int(miscrit_lookup.hp_tier[mid])} spd_tier={int(miscrit_lookup.spd_tier[mid])} "
            f"ea_tier={int(miscrit_lookup.ea_tier[mid])} pa_tier={int(miscrit_lookup.pa_tier[mid])} "
            f"ed_tier={int(miscrit_lookup.ed_tier[mid])} pd_tier={int(miscrit_lookup.pd_tier[mid])} "
            f"hp={int(miscrit_lookup.hp[mid])} spd={int(miscrit_lookup.spd[mid])} "
            f"ea={int(miscrit_lookup.ea[mid])} pa={int(miscrit_lookup.pa[mid])} "
            f"ed={int(miscrit_lookup.ed[mid])} pd={int(miscrit_lookup.pd[mid])} "
            f"attacks={attack_count} ability_ids={ability_ids}"
        )
        shown += 1
        if shown >= rows:
            break

    print("\n=== DEBUG RAW: ABILITY LOOKUP (first rows) ===")
    shown = 0
    for aid in range(len(ability_lookup.exists)):
        if not ability_lookup.exists[aid]:
            continue
        ability_type = ability_type_for_id(ability_lookup, aid).name
        ability_element = ability_element_for_id(ability_lookup, aid).name
        ability_target = ability_target_for_id(ability_lookup, aid).name
        print(
            f"aid={aid} type={ability_type} "
            f"element={ability_element} target={ability_target} "
            f"ap={int(ability_lookup.ap[aid])} acc={int(ability_lookup.accuracy[aid])} "
            f"cd={int(ability_lookup.cooldown[aid])} uses={int(ability_lookup.max_uses[aid])} "
            f"turns={int(ability_lookup.turns[aid])} times={int(ability_lookup.times[aid])} "
            f"true_dmg={int(ability_lookup.true_dmg[aid])}"
        )
        shown += 1
        if shown >= rows:
            break

    print("\n=== DEBUG RAW: EFFECT LOOKUP (first rows) ===")
    for i in range(min(rows, len(effect_lookup.ability_id))):
        effect_type = effect_type_for_effect_id(effect_lookup, i).name
        effect_element = effect_element_from_code(effect_lookup, int(effect_lookup.element_code[i])).name
        effect_target = target_type_from_code(int(effect_lookup.target_code[i])).name
        print(
            f"idx={i} cid={int(effect_lookup.creature_id[i])} slot={int(effect_lookup.ability_slot[i])} "
            f"aid={int(effect_lookup.ability_id[i])} type={effect_type} "
            f"element={effect_element} target={effect_target} "
            f"acc={int(effect_lookup.accuracy[i])} turns={int(effect_lookup.turns[i])} "
            f"dot={int(effect_lookup.dot_ap[i])} add_ap={int(effect_lookup.additional_attack_ap[i])} "
            f"heal_self={int(effect_lookup.hp_heal_self[i])} heal_foe={int(effect_lookup.hp_heal_foe[i])} "
            f"buff_self=[ea:{int(effect_lookup.buff_ea_self[i])},pa:{int(effect_lookup.buff_pa_self[i])},"
            f"ed:{int(effect_lookup.buff_ed_self[i])},pd:{int(effect_lookup.buff_pd_self[i])},"
            f"spd:{int(effect_lookup.buff_spd_self[i])},acc:{int(effect_lookup.buff_acc_self[i])}] "
            f"buff_foe=[ea:{int(effect_lookup.buff_ea_foe[i])},pa:{int(effect_lookup.buff_pa_foe[i])},"
            f"ed:{int(effect_lookup.buff_ed_foe[i])},pd:{int(effect_lookup.buff_pd_foe[i])},"
            f"spd:{int(effect_lookup.buff_spd_foe[i])},acc:{int(effect_lookup.buff_acc_foe[i])}] "
            f"block={int(effect_lookup.block_amount[i])} barbed={int(effect_lookup.barbed_stacks[i])}"
        )
