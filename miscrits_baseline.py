from __future__ import annotations

from typing import TYPE_CHECKING

from miscrits_Effects_Logic import ACTIVE_SLOT_INDEX
from miscrits_abilities import ElementalRelation, get_elemental_relation
from miscrits_lookup_tables import AbilityType, LookupTables, ability_type_for_id

if TYPE_CHECKING:
    from miscrits_simulations import BattleState


def negate_elemental_weakness(battle_state: BattleState) -> bool:
    player_index = int(battle_state.player_on_the_move)
    opponent_index = 1 - player_index

    if battle_state.status.elemental_weakness_removed[player_index, ACTIVE_SLOT_INDEX]:
        return False
    if battle_state.ea[opponent_index, ACTIVE_SLOT_INDEX] <= 2:
        return False

    relation = get_elemental_relation(
        battle_state,
        player_index,
        ACTIVE_SLOT_INDEX,
        opponent_index,
        ACTIVE_SLOT_INDEX,
    )
    return relation == ElementalRelation.ELEMENTAL_DISADVANTAGE


def can_be_sniped(battle_state: BattleState) -> int:
    player_index = int(battle_state.player_on_the_move)
    opponent_index = 1 - player_index

    if battle_state.speed_advantage != opponent_index:
        return -1

    my_active_speed = int(battle_state.spd[player_index, ACTIVE_SLOT_INDEX])
    for slot in range(1, 4):
        if battle_state.miscrit_ids[opponent_index, slot] < 0:
            continue
        if battle_state.current_hp[opponent_index, slot] <= 0:
            continue
        if int(battle_state.spd[opponent_index, slot]) > my_active_speed:
            return slot
    return -1


def choose_strongest_ready_attack_slot_9_to_12(
    battle_state: BattleState,
    tables: LookupTables,
) -> int:
    player_index = int(battle_state.player_on_the_move)
    best_slot = -1
    best_ap = -10**9

    for slot in range(9, 13):
        ability_idx = slot - 1
        ability_id = int(battle_state.ability_ids[player_index, ACTIVE_SLOT_INDEX, ability_idx])
        if ability_id < 0:
            continue
        if int(battle_state.ability_cooldowns[player_index, ACTIVE_SLOT_INDEX, ability_idx]) > 0:
            continue
        if ability_type_for_id(tables.abilities, ability_id) != AbilityType.ATTACK:
            continue
        attack_ap = int(tables.abilities.ap[ability_id])
        if attack_ap > best_ap:
            best_ap = attack_ap
            best_slot = slot

    return best_slot


def _find_first_ready_slot_by_type(
    battle_state: BattleState,
    tables: LookupTables,
    wanted_type: AbilityType,
) -> int:
    player_index = int(battle_state.player_on_the_move)
    for slot in range(1, 13):
        ability_idx = slot - 1
        ability_id = int(battle_state.ability_ids[player_index, ACTIVE_SLOT_INDEX, ability_idx])
        if ability_id < 0:
            continue
        if int(battle_state.ability_cooldowns[player_index, ACTIVE_SLOT_INDEX, ability_idx]) > 0:
            continue
        if ability_type_for_id(tables.abilities, ability_id) == wanted_type:
            return slot
    return -1


def decide_baseline_move_ability_id(
    battle_state: BattleState,
    tables: LookupTables,
) -> int:
    player_index = int(battle_state.player_on_the_move)

    if negate_elemental_weakness(battle_state):
        negate_slot = _find_first_ready_slot_by_type(battle_state, tables, AbilityType.NEGATE)
        if negate_slot > 0:
            return int(battle_state.ability_ids[player_index, ACTIVE_SLOT_INDEX, negate_slot - 1])

    strong_slot = choose_strongest_ready_attack_slot_9_to_12(battle_state, tables)
    if strong_slot > 0:
        return int(battle_state.ability_ids[player_index, ACTIVE_SLOT_INDEX, strong_slot - 1])

    best_attack_slot = -1
    best_attack_ap = -10**9
    for slot in range(1, 13):
        ability_idx = slot - 1
        ability_id = int(battle_state.ability_ids[player_index, ACTIVE_SLOT_INDEX, ability_idx])
        if ability_id < 0:
            continue
        if int(battle_state.ability_cooldowns[player_index, ACTIVE_SLOT_INDEX, ability_idx]) > 0:
            continue
        if ability_type_for_id(tables.abilities, ability_id) != AbilityType.ATTACK:
            continue
        attack_ap = int(tables.abilities.ap[ability_id])
        if attack_ap > best_attack_ap:
            best_attack_ap = attack_ap
            best_attack_slot = slot
    if best_attack_slot > 0:
        return int(battle_state.ability_ids[player_index, ACTIVE_SLOT_INDEX, best_attack_slot - 1])

    for slot in range(1, 13):
        ability_idx = slot - 1
        ability_id = int(battle_state.ability_ids[player_index, ACTIVE_SLOT_INDEX, ability_idx])
        if ability_id < 0:
            continue
        if int(battle_state.ability_cooldowns[player_index, ACTIVE_SLOT_INDEX, ability_idx]) > 0:
            continue
        return ability_id

    return -1
