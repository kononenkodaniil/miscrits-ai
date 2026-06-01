from __future__ import annotations

from enum import IntEnum
from typing import TYPE_CHECKING

import numpy as np

from miscrits_lookup_tables import (
    AbilityElement,
    AbilityType,
    LookupTables,
    TargetType,
    ability_target_for_id,
    ability_type_for_id,
    attack_element_for_id,
    effect_type_for_effect_id,
)
from miscrits_Effects_Logic import *  # noqa: F403

if TYPE_CHECKING:
    from miscrits_lookup_tables import AbilityLookup
    from miscrits_simulations import BattleState


ACTIVE_SLOT_INDEX = 0


class Elements(IntEnum):
    WATER = 0
    FIRE = 1
    NATURE = 2
    LIGHTNING = 3
    WIND = 4
    EARTH = 5
    NONE = -1


class ElementalRelation(IntEnum):
    ELEMENTAL_DISADVANTAGE = -1
    ELEMENTAL_NEUTRAL = 0
    ELEMENTAL_ADVANTAGE = 1


ELEMENT_NAME_TO_CODE = {
    "Water": Elements.WATER,
    "Fire": Elements.FIRE,
    "Nature": Elements.NATURE,
    "Lightning": Elements.LIGHTNING,
    "Wind": Elements.WIND,
    "Earth": Elements.EARTH,
}

ELEMENTAL_ADVANTAGE_PAIRS = {
    (Elements.WATER, Elements.FIRE),
    (Elements.FIRE, Elements.NATURE),
    (Elements.NATURE, Elements.WATER),
    (Elements.LIGHTNING, Elements.WIND),
    (Elements.WIND, Elements.EARTH),
    (Elements.EARTH, Elements.LIGHTNING),
}


def _get_slot_elements(
    battle_state: BattleState,
    player_idx: int,
    slot_idx: int,
) -> tuple[int, ...]:
    first = battle_state.element_1_code[player_idx, slot_idx]
    second = battle_state.element_2_code[player_idx, slot_idx]
    elements: list[int] = []
    if first != Elements.NONE:
        elements.append(first)
    if second != Elements.NONE and second != first:
        elements.append(second)
    return tuple(elements)


def get_elemental_relation(
    battle_state: BattleState,
    attacker_player_idx: int,
    attacker_slot_idx: int,
    defender_player_idx: int,
    defender_slot_idx: int,
) -> ElementalRelation:
    attacker_elements = _get_slot_elements(battle_state, attacker_player_idx, attacker_slot_idx)
    defender_elements = _get_slot_elements(battle_state, defender_player_idx, defender_slot_idx)

    has_advantage = any(
        (Elements(attacker_element), Elements(defender_element)) in ELEMENTAL_ADVANTAGE_PAIRS
        for attacker_element in attacker_elements
        for defender_element in defender_elements
    )
    if has_advantage:
        return ElementalRelation.ELEMENTAL_ADVANTAGE

    defender_ignores_weakness = (
        battle_state.status.elemental_weakness_removed[defender_player_idx, defender_slot_idx] > 0
    )
    if defender_ignores_weakness:
        return ElementalRelation.ELEMENTAL_NEUTRAL

    has_disadvantage = any(
        (Elements(defender_element), Elements(attacker_element)) in ELEMENTAL_ADVANTAGE_PAIRS
        for attacker_element in attacker_elements
        for defender_element in defender_elements
    )
    if has_disadvantage:
        return ElementalRelation.ELEMENTAL_DISADVANTAGE

    return ElementalRelation.ELEMENTAL_NEUTRAL


def _get_effect_ids_for_active_ability(
    battle_state: BattleState,
    attacker_player_idx: int,
    selected_ability_id: int,
    tables: LookupTables,
) -> list[int]:
    attacker_miscrit_id = int(battle_state.miscrit_ids[attacker_player_idx, ACTIVE_SLOT_INDEX])
    if attacker_miscrit_id < 0:
        return []

    active_ability_ids = battle_state.ability_ids[attacker_player_idx, ACTIVE_SLOT_INDEX]
    matched_slots = np.where(active_ability_ids == selected_ability_id)[0]
    if matched_slots.size == 0:
        return []

    # effects lookup uses 1-based ability_slot from CSV.
    ability_slot = int(matched_slots[0]) + 1
    effects_table = tables.effects

    if attacker_miscrit_id >= effects_table.start_by_instance.shape[0]:
        return []
    if ability_slot >= effects_table.start_by_instance.shape[1]:
        return []

    start_idx = int(effects_table.start_by_instance[attacker_miscrit_id, ability_slot])
    end_idx = int(effects_table.end_by_instance[attacker_miscrit_id, ability_slot])
    if start_idx < 0 or end_idx <= start_idx:
        return []

    effect_ids: list[int] = []
    for effect_id in range(start_idx, end_idx):
        if int(effects_table.ability_id[effect_id]) == selected_ability_id:
            effect_ids.append(effect_id)
    return effect_ids


def calculate_damage(
    battle_state: BattleState,
    attacker_player_idx: int,
    attacker_slot_idx: int,
    defender_player_idx: int,
    defender_slot_idx: int,
    selected_ability_id: int,
    abilities_table: AbilityLookup,
) -> tuple[str, int]:
    if selected_ability_id < 0:
        return ("MISSED", 0)

    elemental_relation = get_elemental_relation(
        battle_state,
        attacker_player_idx,
        attacker_slot_idx,
        defender_player_idx,
        defender_slot_idx,
    )

    attacker_elemental_attack = battle_state.ea[attacker_player_idx, attacker_slot_idx] + battle_state.status.buff_ea[attacker_player_idx, attacker_slot_idx]
    attacker_physical_attack = battle_state.pa[attacker_player_idx, attacker_slot_idx] + battle_state.status.buff_pa[attacker_player_idx, attacker_slot_idx]

    defender_elemental_defense = battle_state.ed[defender_player_idx, defender_slot_idx] + battle_state.status.buff_ed[defender_player_idx, defender_slot_idx]
    defender_physical_defense = battle_state.pd[defender_player_idx, defender_slot_idx] + battle_state.status.buff_pd[defender_player_idx, defender_slot_idx]

    attack_element = attack_element_for_id(abilities_table, selected_ability_id)
    attack_ap = abilities_table.ap[selected_ability_id]
    attack_accuracy = abilities_table.accuracy[selected_ability_id]
    raw_attack_times = abilities_table.times[selected_ability_id]
    attack_times = 1 if raw_attack_times <= 0 else raw_attack_times

    if attack_element == AbilityElement.PHYSICAL:
        damage_per_hit = int(abs(attacker_physical_attack - defender_physical_defense) + attack_ap)
    else:
        damage_per_hit = int(abs(attacker_elemental_attack - defender_elemental_defense) + attack_ap)
        if elemental_relation == ElementalRelation.ELEMENTAL_ADVANTAGE:
            damage_per_hit = int(damage_per_hit * 1.5)
        elif elemental_relation == ElementalRelation.ELEMENTAL_DISADVANTAGE:
            damage_per_hit = int(damage_per_hit * 0.5)

    if attack_accuracy < 0:
        attack_accuracy = 100
    attack_accuracy = max(0, min(100, attack_accuracy))

    total_damage = 0
    missed_any_repeat = False
    for _ in range(attack_times):
        hit_roll = float(np.random.random() * 100.0)
        if hit_roll < attack_accuracy:
            dispersion_multiplier = float(np.random.uniform(0.95, 1.05))
            dispersed_damage = int(round(damage_per_hit * dispersion_multiplier))
            total_damage += max(0, dispersed_damage)
            continue
        missed_any_repeat = True
        break

    return ("MISSED" if missed_any_repeat else "HIT", total_damage)


def use_ability_as_effect(
    battle_state: BattleState,
    attacker_player_idx: int,
    defender_player_idx: int,
    selected_ability_id: int,
    tables: LookupTables,
) -> None:
    if selected_ability_id < 0:
        print("Selected ability id is invalid, skipping.")
        return

    ability_table = tables.abilities
    if selected_ability_id >= len(ability_table.exists) or not bool(ability_table.exists[selected_ability_id]):
        print(f"Ability id {selected_ability_id} not found in lookup, skipping.")
        return

    ability_ap = ability_table.ap[selected_ability_id]
    ability_turns = ability_table.turns[selected_ability_id]
    ability_buff_ea_self = ability_table.buff_ea_self[selected_ability_id]
    ability_buff_pa_self = ability_table.buff_pa_self[selected_ability_id]
    ability_buff_ed_self = ability_table.buff_ed_self[selected_ability_id]
    ability_buff_pd_self = ability_table.buff_pd_self[selected_ability_id]
    ability_buff_spd_self = ability_table.buff_spd_self[selected_ability_id]
    ability_buff_acc_self = ability_table.buff_acc_self[selected_ability_id]
    ability_buff_ea_foe = ability_table.buff_ea_foe[selected_ability_id]
    ability_buff_pa_foe = ability_table.buff_pa_foe[selected_ability_id]
    ability_buff_ed_foe = ability_table.buff_ed_foe[selected_ability_id]
    ability_buff_pd_foe = ability_table.buff_pd_foe[selected_ability_id]
    ability_buff_spd_foe = ability_table.buff_spd_foe[selected_ability_id]
    ability_buff_acc_foe = ability_table.buff_acc_foe[selected_ability_id]

    ability_type = ability_type_for_id(ability_table, selected_ability_id)
    ability_target = ability_target_for_id(ability_table, selected_ability_id)
    target_player_idx = attacker_player_idx if ability_target == TargetType.SELF else defender_player_idx
    attacker_miscrit_id = int(battle_state.miscrit_ids[attacker_player_idx, ACTIVE_SLOT_INDEX])

    if ability_type in {AbilityType.ATTACK, AbilityType.BOT, AbilityType.DOT}:
        return

    if ability_type == AbilityType.BUFF:
        if ability_target == TargetType.SELF:
            apply_buff(
                battle_state,
                attacker_player_idx,
                ability_buff_ea_self,
                ability_buff_pa_self,
                ability_buff_ed_self,
                ability_buff_pd_self,
                ability_buff_spd_self,
                ability_buff_acc_self,
            )
        else:
            apply_buff(
                battle_state,
                defender_player_idx,
                ability_buff_ea_foe,
                ability_buff_pa_foe,
                ability_buff_ed_foe,
                ability_buff_pd_foe,
                ability_buff_spd_foe,
                ability_buff_acc_foe,
            )
        return

    if ability_type == AbilityType.HEAL:
        apply_heal(battle_state, target_player_idx, hp_delta=ability_ap)
        return
    if ability_type == AbilityType.BARBED:
        apply_barbed(battle_state, target_player_idx, barbed_stacks=ability_ap)
        return
    if ability_type == AbilityType.BLOCK:
        apply_block(battle_state, target_player_idx, block_amount=ability_ap)
        return
    if ability_type == AbilityType.POISON:
        apply_poison(
            battle_state,
            target_player_idx,
            poison_power=ability_ap,
            poison_duration=ability_turns,
            source_ability_id=selected_ability_id,
            source_miscrit_id=attacker_miscrit_id,
        )
        return
    if ability_type == AbilityType.BLEED:
        apply_bleed(battle_state, target_player_idx, bleed_duration=ability_turns)
        return
    if ability_type == AbilityType.HOT:
        apply_hot(battle_state, target_player_idx, hot_power=ability_ap, hot_duration=ability_turns)
        return
    if ability_type == AbilityType.DISEASE:
        apply_disease(battle_state, target_player_idx, damage=ability_ap, duration=ability_turns)
        return
    if ability_type == AbilityType.SWITCHCURSE:
        apply_switch_curse(battle_state, target_player_idx, duration=ability_turns)
        return
    if ability_type == AbilityType.CONFUSE:
        turns = ability_turns
        apply_confuse(battle_state, target_player_idx, confuse_turns=turns, confuse_immunity_turns=turns + 1)
        return
    if ability_type == AbilityType.SLEEP:
        turns = ability_turns
        apply_sleep(battle_state, target_player_idx, sleep_turns=turns, sleep_immunity_turns=turns + 1)
        return
    if ability_type == AbilityType.PARALYZE:
        turns = ability_turns
        apply_paralyze(
            battle_state,
            target_player_idx,
            paralyze_turns=turns,
            paralyze_immunity_turns=turns + 1,
        )
        return
    if ability_type == AbilityType.CI:
        apply_confuse_immunity(battle_state, target_player_idx, confuse_immunity_turns=ability_turns)
        return
    if ability_type == AbilityType.SI:
        apply_sleep_immunity(battle_state, target_player_idx, sleep_immunity_turns=ability_turns)
        return
    if ability_type == AbilityType.PI:
        apply_paralyze_immunity(battle_state, target_player_idx, paralyze_immunity_turns=ability_turns)
        return
    if ability_type == AbilityType.ANTIHEAL:
        apply_anti_heal(battle_state, target_player_idx, anti_heal_turns=ability_turns)
        return
    if ability_type == AbilityType.NEGATE:
        apply_elemental_weakness_removal(battle_state, target_player_idx, turns=ability_turns)
        return
    if ability_type == AbilityType.CLEANSER:
        apply_cleanse(battle_state, target_player_idx)
        return
    if ability_type == AbilityType.LIFESTEAL:
        apply_life_steal(battle_state, attacker_player_idx, defender_player_idx, steal_amount=ability_ap)
        return
    if ability_type == AbilityType.AI:
        apply_anti_heal_immunity(
            battle_state,
            target_player_idx,
            anti_heal_immunity_turns=ability_turns,
        )
        return
    if ability_type == AbilityType.ETHEREAL:
        apply_ethereal(battle_state, target_player_idx, ethereal_turns=ability_turns)
        return
    if ability_type == AbilityType.PURGE:
        apply_purge(battle_state, target_player_idx)
        return
    if ability_type == AbilityType.SURPRISE:
        apply_surprise(battle_state, target_player_idx)
        return
    if ability_type == AbilityType.STATS_CHAOS:
        apply_stats_chaos(battle_state, target_player_idx)
        return
    if ability_type == AbilityType.STATS_PACIFIC:
        apply_stats_pacific(battle_state, target_player_idx)
        return
    if ability_type == AbilityType.STATS_STEAL:
        amount = ability_ap if ability_ap > 0 else 0
        apply_stats_steal(
            battle_state,
            attacker_player_idx,
            defender_player_idx,
            amount=amount,
        )
        return


def use_ability(
    battle_state: BattleState,
    attacker_player_idx: int,
    defender_player_idx: int,
    selected_ability_id: int,
    tables: LookupTables,
) -> list[str]:
    if selected_ability_id < 0:
        print("Selected ability id is invalid, skipping.")
        return []

    ability_table = tables.abilities
    if selected_ability_id >= len(ability_table.exists) or not bool(ability_table.exists[selected_ability_id]):
        print(f"Ability id {selected_ability_id} not found in lookup, skipping.")
        return []

    ability_name = ""
    if ability_table.name_by_id is not None and selected_ability_id < len(ability_table.name_by_id):
        raw_name = ability_table.name_by_id[selected_ability_id]
        if isinstance(raw_name, str):
            ability_name = raw_name

    ability_type = ability_type_for_id(ability_table, selected_ability_id)
    damage_amount = 0

    if ability_type != AbilityType.ATTACK:
        use_ability_as_effect(
            battle_state,
            attacker_player_idx,
            defender_player_idx,
            selected_ability_id,
            tables,
        )
    else:
        calculate_damage_result, damage_amount = calculate_damage(
            battle_state,
            attacker_player_idx,
            ACTIVE_SLOT_INDEX,
            defender_player_idx,
            ACTIVE_SLOT_INDEX,
            selected_ability_id,
            tables.abilities,
        )
        battle_state.current_hp[defender_player_idx, ACTIVE_SLOT_INDEX] = max(
            0,
            battle_state.current_hp[defender_player_idx, ACTIVE_SLOT_INDEX] - damage_amount,
        )

    effect_ids = _get_effect_ids_for_active_ability(
        battle_state,
        attacker_player_idx,
        selected_ability_id,
        tables,
    )
    executed_effects: list[str] = []
    for effect_id in effect_ids:
        effect_type_name = effect_type_for_effect_id(tables.effects, effect_id).name
        was_applied = bool(apply_effect(battle_state, tables.effects, effect_id))
        state = "applied" if was_applied else "missed"
        executed_effects.append(f"{effect_type_name} ({state})")
    return executed_effects
