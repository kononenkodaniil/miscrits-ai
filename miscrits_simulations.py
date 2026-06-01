from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from miscrits_objects import (
    MISCRIT_SECOND_ELEMENT_MAGIC,
    Miscrit,
    get_random_miscrit_packs,
    rarity_to_points,
)
from miscrits_lookup_tables import (
    LookupTables,
    ability_type_for_id,
    debug_print_lookups,
)
from miscrits_baseline import decide_baseline_move_ability_id
# Import full effect logic into simulation namespace.
from miscrits_Effects_Logic import *  # noqa: F403
from miscrits_abilities import ELEMENT_NAME_TO_CODE, Elements, use_ability

# Global simulation constants.
NUMBER_OF_PLAYERS = 2
AMOUNT_OF_MISCRITS = 4
PACK_POINTS = 12
MAX_ABILITIES_PER_MISCRIT = 12
MISSING_ID = -1
FIRST_PACK_INDEX = 1
DEBUG_LOOKUP_ROWS = 10
ACTIVE_SLOT_INDEX = 0
PLAYER_ONE_INDEX = 0
PLAYER_TWO_INDEX = 1
DEFAULT_PLAYER_ON_THE_MOVE = PLAYER_ONE_INDEX
MAX_STACKING_EFFECT_SOURCES = 64


@dataclass
class BattleStatusState:
    # Runtime status placeholders (all zero at initialization).
    ethereal: np.ndarray
    confuse: np.ndarray
    sleep: np.ndarray
    confuse_immunity: np.ndarray
    sleep_immunity: np.ndarray
    paralyze_immunity: np.ndarray
    anti_heal_immunity: np.ndarray
    paralyze: np.ndarray

    poison_power: np.ndarray
    poison_duration: np.ndarray
    poison_source_ability_id: np.ndarray
    poison_source_miscrit_id: np.ndarray
    dot_power: np.ndarray
    dot_duration: np.ndarray
    dot_source_ability_id: np.ndarray
    dot_source_miscrit_id: np.ndarray
    hot_power: np.ndarray
    hot_duration: np.ndarray
    bleed_damage: np.ndarray
    bleed_duration: np.ndarray
    switch_curse_damage: np.ndarray
    switch_curse_duration: np.ndarray
    disease_damage: np.ndarray
    disease_duration: np.ndarray
    block_amount: np.ndarray
    barbed_stacks: np.ndarray

    bot_power_self: np.ndarray
    bot_duration: np.ndarray
    bot_keys_mask: np.ndarray
    elemental_weakness_removed: np.ndarray

    buff_ea: np.ndarray
    buff_pa: np.ndarray
    buff_ed: np.ndarray
    buff_pd: np.ndarray
    buff_spd: np.ndarray
    buff_acc: np.ndarray


@dataclass
class BattleState:
    # Base selected teams (NUMBER_OF_PLAYERS x AMOUNT_OF_MISCRITS slots).
    miscrit_ids: np.ndarray
    element_1_code: np.ndarray
    element_2_code: np.ndarray
    current_hp: np.ndarray
    max_hp: np.ndarray
    spd: np.ndarray
    ea: np.ndarray
    pa: np.ndarray
    ed: np.ndarray
    pd: np.ndarray

    # Ability ids for each selected miscrit, padded with -1.
    ability_ids: np.ndarray
    # Per-ability cooldown remaining (0 = ready), shape matches ability_ids.
    ability_cooldowns: np.ndarray

    # Runtime mutable placeholders.
    status: BattleStatusState
    player_on_the_move: np.int8
    speed_advantage: np.int16


def initialize_simulation_tables(include_debug_strings: bool = True) -> LookupTables:
    return LookupTables.initialize(
        base_dir=".",
        attacks_csv="miscrits_attacks.csv",
        effects_csv="miscrits_effects.csv",
        stat_ranges_csv="stat_tier_numeric_ranges.csv",
        include_debug_strings=include_debug_strings,
    )


def initialize_battle_state_from_packs(
    tables: LookupTables,
    packs: List[List[Miscrit]],
    max_abilities_per_miscrit: int = MAX_ABILITIES_PER_MISCRIT,
) -> BattleState:
    miscrit_ids = np.full((NUMBER_OF_PLAYERS, AMOUNT_OF_MISCRITS), MISSING_ID, dtype=np.int16)
    element_1_code = np.full((NUMBER_OF_PLAYERS, AMOUNT_OF_MISCRITS), Elements.NONE, dtype=np.int8)
    element_2_code = np.full((NUMBER_OF_PLAYERS, AMOUNT_OF_MISCRITS), Elements.NONE, dtype=np.int8)
    max_hp = np.zeros((NUMBER_OF_PLAYERS, AMOUNT_OF_MISCRITS), dtype=np.int16)
    current_hp = np.zeros((NUMBER_OF_PLAYERS, AMOUNT_OF_MISCRITS), dtype=np.int16)
    spd = np.zeros((NUMBER_OF_PLAYERS, AMOUNT_OF_MISCRITS), dtype=np.int16)
    ea = np.zeros((NUMBER_OF_PLAYERS, AMOUNT_OF_MISCRITS), dtype=np.int16)
    pa = np.zeros((NUMBER_OF_PLAYERS, AMOUNT_OF_MISCRITS), dtype=np.int16)
    ed = np.zeros((NUMBER_OF_PLAYERS, AMOUNT_OF_MISCRITS), dtype=np.int16)
    pd = np.zeros((NUMBER_OF_PLAYERS, AMOUNT_OF_MISCRITS), dtype=np.int16)
    ability_ids = np.full(
        (NUMBER_OF_PLAYERS, AMOUNT_OF_MISCRITS, max_abilities_per_miscrit),
        MISSING_ID,
        dtype=np.int16,
    )
    ability_cooldowns = np.zeros(
        (NUMBER_OF_PLAYERS, AMOUNT_OF_MISCRITS, max_abilities_per_miscrit),
        dtype=np.int16,
    )

    for player_idx in range(min(NUMBER_OF_PLAYERS, len(packs))):
        for slot_idx in range(min(AMOUNT_OF_MISCRITS, len(packs[player_idx]))):
            miscrit = packs[player_idx][slot_idx]
            mid = miscrit.miscrit_id
            miscrit_ids[player_idx, slot_idx] = np.int16(mid)
            primary_name = (miscrit.element_1 if getattr(miscrit, "element_1", None) else miscrit.element) or ""
            secondary_name = getattr(miscrit, "element_2", None) or MISCRIT_SECOND_ELEMENT_MAGIC
            element_1_code[player_idx, slot_idx] = np.int8(
                ELEMENT_NAME_TO_CODE.get(primary_name, Elements.NONE)
            )
            if secondary_name == MISCRIT_SECOND_ELEMENT_MAGIC:
                element_2_code[player_idx, slot_idx] = np.int8(Elements.NONE)
            else:
                element_2_code[player_idx, slot_idx] = np.int8(
                    ELEMENT_NAME_TO_CODE.get(secondary_name, Elements.NONE)
                )

            max_hp[player_idx, slot_idx] = np.int16(tables.miscrits.hp[mid])
            current_hp[player_idx, slot_idx] = np.int16(tables.miscrits.hp[mid])
            spd[player_idx, slot_idx] = np.int16(tables.miscrits.spd[mid])
            ea[player_idx, slot_idx] = np.int16(tables.miscrits.ea[mid])
            pa[player_idx, slot_idx] = np.int16(tables.miscrits.pa[mid])
            ed[player_idx, slot_idx] = np.int16(tables.miscrits.ed[mid])
            pd[player_idx, slot_idx] = np.int16(tables.miscrits.pd[mid])

            attack_start = tables.miscrits.attack_start[mid]
            attack_end = tables.miscrits.attack_end[mid]
            if attack_start >= 0 and attack_end > attack_start:
                ids = tables.miscrits.attack_ids_flat[attack_start:attack_end]
                count = min(len(ids), max_abilities_per_miscrit)
                ability_ids[player_idx, slot_idx, :count] = ids[:count].astype(np.int16)

    zeros_u8 = np.zeros((NUMBER_OF_PLAYERS, AMOUNT_OF_MISCRITS), dtype=np.uint8)
    zeros_i16 = np.zeros((NUMBER_OF_PLAYERS, AMOUNT_OF_MISCRITS), dtype=np.int16)
    zeros_u8_stack = np.zeros(
        (NUMBER_OF_PLAYERS, AMOUNT_OF_MISCRITS, MAX_STACKING_EFFECT_SOURCES),
        dtype=np.uint8,
    )
    zeros_i16_stack = np.zeros(
        (NUMBER_OF_PLAYERS, AMOUNT_OF_MISCRITS, MAX_STACKING_EFFECT_SOURCES),
        dtype=np.int16,
    )
    missing_i16_stack = np.full(
        (NUMBER_OF_PLAYERS, AMOUNT_OF_MISCRITS, MAX_STACKING_EFFECT_SOURCES),
        MISSING_ID,
        dtype=np.int16,
    )
    status = BattleStatusState(
        ethereal=zeros_u8.copy(),
        confuse=zeros_u8.copy(),
        sleep=zeros_u8.copy(),
        confuse_immunity=zeros_u8.copy(),
        sleep_immunity=zeros_u8.copy(),
        paralyze_immunity=zeros_u8.copy(),
        anti_heal_immunity=zeros_u8.copy(),
        paralyze=zeros_u8.copy(),
        poison_power=zeros_i16_stack.copy(),
        poison_duration=zeros_u8_stack.copy(),
        poison_source_ability_id=missing_i16_stack.copy(),
        poison_source_miscrit_id=missing_i16_stack.copy(),
        dot_power=zeros_i16_stack.copy(),
        dot_duration=zeros_u8_stack.copy(),
        dot_source_ability_id=missing_i16_stack.copy(),
        dot_source_miscrit_id=missing_i16_stack.copy(),
        hot_power=zeros_i16.copy(),
        hot_duration=zeros_u8.copy(),
        bleed_damage=zeros_i16.copy(),
        bleed_duration=zeros_u8.copy(),
        switch_curse_damage=zeros_i16.copy(),
        switch_curse_duration=zeros_u8.copy(),
        disease_damage=zeros_i16.copy(),
        disease_duration=zeros_u8.copy(),
        block_amount=zeros_i16.copy(),
        barbed_stacks=zeros_i16.copy(),
        bot_power_self=zeros_i16.copy(),
        bot_duration=zeros_u8.copy(),
        bot_keys_mask=zeros_u8.copy(),
        elemental_weakness_removed=zeros_u8.copy(),
        buff_ea=zeros_i16.copy(),
        buff_pa=zeros_i16.copy(),
        buff_ed=zeros_i16.copy(),
        buff_pd=zeros_i16.copy(),
        buff_spd=zeros_i16.copy(),
        buff_acc=zeros_i16.copy(),
    )

    return BattleState(
        miscrit_ids=miscrit_ids,
        element_1_code=element_1_code,
        element_2_code=element_2_code,
        current_hp=current_hp,
        max_hp=max_hp,
        spd=spd,
        ea=ea,
        pa=pa,
        ed=ed,
        pd=pd,
        ability_ids=ability_ids,
        ability_cooldowns=ability_cooldowns,
        status=status,
        player_on_the_move=np.int8(DEFAULT_PLAYER_ON_THE_MOVE),
        speed_advantage=np.int16(0),
    )

def get_slot_buffs_tuple(
    battle_state: BattleState,
    player_idx: int,
    slot_idx: int,
) -> tuple[int, int, int, int, int, int]:
    # Order: EA, PA, ED, PD, SPD, ACC
    return (
        battle_state.status.buff_ea[player_idx, slot_idx],
        battle_state.status.buff_pa[player_idx, slot_idx],
        battle_state.status.buff_ed[player_idx, slot_idx],
        battle_state.status.buff_pd[player_idx, slot_idx],
        battle_state.status.buff_spd[player_idx, slot_idx],
        battle_state.status.buff_acc[player_idx, slot_idx],
    )


def get_slot_stats_tuple(
    battle_state: BattleState,
    player_idx: int,
    slot_idx: int,
) -> tuple[int, int, int, int, int, int, int]:
    # Order: current_hp, max_hp, SPD, EA, PA, ED, PD
    return (
        battle_state.current_hp[player_idx, slot_idx],
        battle_state.max_hp[player_idx, slot_idx],
        battle_state.spd[player_idx, slot_idx],
        battle_state.ea[player_idx, slot_idx],
        battle_state.pa[player_idx, slot_idx],
        battle_state.ed[player_idx, slot_idx],
        battle_state.pd[player_idx, slot_idx],
    )

def allow_switch(battle_state: BattleState, player_idx: int, target_slot_index: int) -> bool:
    # Placeholder for switch allowance logic (e.g., checking for root, switch lock, etc.).

    if battle_state.status.paralyze[player_idx, ACTIVE_SLOT_INDEX] > 0:
        return False
    
    if battle_state.current_hp[player_idx, target_slot_index] <= 0:
        return False
    
    return True

def _swap_in_row(row, left_slot_index: int, right_slot_index: int) -> None:
    """Swap two slots inside a single player's row."""
    tmp = row[left_slot_index]
    row[left_slot_index] = row[right_slot_index]
    row[right_slot_index] = tmp

def _swap_ability_row(
    ability_ids: np.ndarray,
    player_idx: int,
    left_slot_index: int,
    right_slot_index: int,
) -> None:
    """
    ability_ids is shape (players, slots, ability_slots)
    Swap ability_ids[player_idx, left_slot_index, :] <-> ability_ids[player_idx, right_slot_index, :]
    """
    # Copy one side (must copy to avoid aliasing).
    tmp = ability_ids[player_idx, left_slot_index].copy()
    ability_ids[player_idx, left_slot_index] = ability_ids[player_idx, right_slot_index]
    ability_ids[player_idx, right_slot_index] = tmp

def decrement_ability_cooldowns_for_active_miscrit(
    battle_state: BattleState,
    player_idx: int,
) -> None:
    row = battle_state.ability_cooldowns[player_idx, ACTIVE_SLOT_INDEX]
    row[row > 0] -= 1


def set_used_ability_cooldown(
    battle_state: BattleState,
    tables: LookupTables,
    player_idx: int,
    selected_ability_slot: int,
) -> None:
    ability_idx = selected_ability_slot - 1
    if ability_idx < 0 or ability_idx >= MAX_ABILITIES_PER_MISCRIT:
        return

    ability_id = int(battle_state.ability_ids[player_idx, ACTIVE_SLOT_INDEX, ability_idx])
    if ability_id < 0:
        return

    base_cooldown = int(tables.abilities.cooldown[ability_id])
    if base_cooldown < 0:
        base_cooldown = 0
    battle_state.ability_cooldowns[player_idx, ACTIVE_SLOT_INDEX, ability_idx] = np.int16(base_cooldown)


def _iter_base_arrays(bs):
    return (
        bs.miscrit_ids,
        bs.element_1_code,
        bs.element_2_code,
        bs.current_hp,
        bs.max_hp,
        bs.spd,
        bs.ea,
        bs.pa,
        bs.ed,
        bs.pd,
    )

def _iter_status_arrays(bs):
    st = bs.status
    return (
        st.ethereal,
        st.confuse,
        st.sleep,
        st.confuse_immunity,
        st.sleep_immunity,
        st.paralyze_immunity,
        st.anti_heal_immunity,
        st.paralyze,
        st.poison_power,
        st.poison_duration,
        st.poison_source_ability_id,
        st.poison_source_miscrit_id,
        st.dot_power,
        st.dot_duration,
        st.dot_source_ability_id,
        st.dot_source_miscrit_id,
        st.hot_power,
        st.hot_duration,
        st.bleed_damage,
        st.bleed_duration,
        st.switch_curse_damage,
        st.switch_curse_duration,
        st.disease_damage,
        st.disease_duration,
        st.block_amount,
        st.barbed_stacks,
        st.bot_power_self,
        st.bot_duration,
        st.bot_keys_mask,
        st.elemental_weakness_removed,
        st.buff_ea,
        st.buff_pa,
        st.buff_ed,
        st.buff_pd,
        st.buff_spd,
        st.buff_acc,
    )

def switch_miscrit(battle_state: BattleState, target_slot_index: int) -> bool:
    active_player_index = battle_state.player_on_the_move

    if target_slot_index < 0 or target_slot_index >= AMOUNT_OF_MISCRITS:
        print(f"Invalid switch slot {target_slot_index}")
        return False

    if target_slot_index == ACTIVE_SLOT_INDEX:
        return False

    if not allow_switch(battle_state, active_player_index, target_slot_index):
        print(f"Switch not allowed for player {active_player_index} to slot {target_slot_index}")
        return False

    active_slot_index = ACTIVE_SLOT_INDEX
    incoming_slot_index = target_slot_index

    # Outgoing active miscrit loses volatile status on switch out.
    # Keep this BEFORE swapping statuses so the cleared effects follow the outgoing miscrit.
    clear_status_effects(battle_state, active_player_index)

    # Swap all base per-miscrit fields for this player.
    for base_state_array in _iter_base_arrays(battle_state):
        player_row = base_state_array[active_player_index]  # view: shape (AMOUNT_OF_MISCRITS,)
        _swap_in_row(player_row, active_slot_index, incoming_slot_index)

    # ability_ids has 3rd dimension (ability slots)
    _swap_ability_row(
        battle_state.ability_ids,
        active_player_index,
        active_slot_index,
        incoming_slot_index,
    )
    _swap_ability_row(
        battle_state.ability_cooldowns,
        active_player_index,
        active_slot_index,
        incoming_slot_index,
    )

    # Swap all status arrays so status remains attached to the same miscrit.
    for status_array in _iter_status_arrays(battle_state):
        player_row = status_array[active_player_index]
        _swap_in_row(player_row, active_slot_index, incoming_slot_index)

    # Requested behavior: reset all cooldowns to ready after switching.
    battle_state.ability_cooldowns[active_player_index, :, :] = 0

    return True


def _force_switch_player_to_slot(
    battle_state: BattleState,
    player_idx: int,
    target_slot_index: int,
) -> bool:
    if target_slot_index <= ACTIVE_SLOT_INDEX or target_slot_index >= AMOUNT_OF_MISCRITS:
        return False
    if battle_state.current_hp[player_idx, target_slot_index] <= 0:
        return False
    if battle_state.miscrit_ids[player_idx, target_slot_index] < 0:
        return False

    active_slot_index = ACTIVE_SLOT_INDEX
    incoming_slot_index = target_slot_index

    for base_state_array in _iter_base_arrays(battle_state):
        player_row = base_state_array[player_idx]
        _swap_in_row(player_row, active_slot_index, incoming_slot_index)

    _swap_ability_row(
        battle_state.ability_ids,
        player_idx,
        active_slot_index,
        incoming_slot_index,
    )
    _swap_ability_row(
        battle_state.ability_cooldowns,
        player_idx,
        active_slot_index,
        incoming_slot_index,
    )

    for status_array in _iter_status_arrays(battle_state):
        player_row = status_array[player_idx]
        _swap_in_row(player_row, active_slot_index, incoming_slot_index)

    return True


def shift_left_if_active_fainted(battle_state: BattleState, player_idx: int) -> bool:
    if battle_state.current_hp[player_idx, ACTIVE_SLOT_INDEX] > 0:
        return False

    # Active miscrit is fainted; compact lineup left: 1->0, 2->1, 3->2, and so on.
    for base_state_array in _iter_base_arrays(battle_state):
        player_row = base_state_array[player_idx]
        first_value = player_row[ACTIVE_SLOT_INDEX]
        player_row[:-1] = player_row[1:]
        player_row[-1] = first_value

    # ability_ids has 3rd dimension (ability slots)
    player_abilities = battle_state.ability_ids[player_idx]
    first_abilities = player_abilities[ACTIVE_SLOT_INDEX].copy()
    player_abilities[:-1] = player_abilities[1:]
    player_abilities[-1] = first_abilities
    player_cooldowns = battle_state.ability_cooldowns[player_idx]
    first_cooldowns = player_cooldowns[ACTIVE_SLOT_INDEX].copy()
    player_cooldowns[:-1] = player_cooldowns[1:]
    player_cooldowns[-1] = first_cooldowns

    for status_array in _iter_status_arrays(battle_state):
        player_row = status_array[player_idx]
        first_value = player_row[ACTIVE_SLOT_INDEX]
        player_row[:-1] = player_row[1:]
        player_row[-1] = first_value

    return True


def player_has_alive_miscrit(battle_state: BattleState, player_idx: int) -> bool:
    for slot_idx in range(AMOUNT_OF_MISCRITS):
        if battle_state.miscrit_ids[player_idx, slot_idx] >= 0 and battle_state.current_hp[player_idx, slot_idx] > 0:
            return True
    return False

def initialize_game_state(battle_state: BattleState) -> None:
    first_player_speed = battle_state.spd[PLAYER_ONE_INDEX, ACTIVE_SLOT_INDEX]
    second_player_speed = battle_state.spd[PLAYER_TWO_INDEX, ACTIVE_SLOT_INDEX]

    if first_player_speed >= second_player_speed:
        battle_state.player_on_the_move = np.int8(PLAYER_ONE_INDEX)
        battle_state.speed_advantage = np.int16(PLAYER_TWO_INDEX)
        return

    battle_state.player_on_the_move = np.int8(PLAYER_TWO_INDEX)
    battle_state.speed_advantage = np.int16(PLAYER_ONE_INDEX)


def print_player_slots_snapshot(battle_state: BattleState, player_idx: int, title: str) -> None:
    print(title)
    for slot_idx in range(AMOUNT_OF_MISCRITS):
        print(
            f"  slot={slot_idx} "
            f"id={battle_state.miscrit_ids[player_idx, slot_idx]} "
            f"element_1_code={battle_state.element_1_code[player_idx, slot_idx]} "
            f"element_2_code={battle_state.element_2_code[player_idx, slot_idx]} "
            f"hp={battle_state.current_hp[player_idx, slot_idx]}/{battle_state.max_hp[player_idx, slot_idx]} "
            f"spd={battle_state.spd[player_idx, slot_idx]} "
            f"ea={battle_state.ea[player_idx, slot_idx]} "
            f"pa={battle_state.pa[player_idx, slot_idx]} "
            f"ed={battle_state.ed[player_idx, slot_idx]} "
            f"pd={battle_state.pd[player_idx, slot_idx]} "
            f"abilities={battle_state.ability_ids[player_idx, slot_idx].tolist()}"
        )


def _element_code_to_name(code: int) -> str:
    if int(code) == int(Elements.NONE):
        return "None"
    try:
        return Elements(int(code)).name.title()
    except ValueError:
        return "Unknown"


def _active_miscrit_summary(
    battle_state: BattleState,
    tables: LookupTables,
    player_idx: int,
) -> str:
    slot = ACTIVE_SLOT_INDEX
    mid = int(battle_state.miscrit_ids[player_idx, slot])
    miscrit_name = f"id={mid}"
    if mid in tables.repo.by_id and tables.repo.by_id[mid].name:
        miscrit_name = str(tables.repo.by_id[mid].name)
    element_1 = _element_code_to_name(int(battle_state.element_1_code[player_idx, slot]))
    element_2 = _element_code_to_name(int(battle_state.element_2_code[player_idx, slot]))
    if element_2 == "None" or element_2 == element_1:
        elements = element_1
    else:
        elements = f"{element_1}/{element_2}"
    hp_cur = int(battle_state.current_hp[player_idx, slot])
    hp_max = int(battle_state.max_hp[player_idx, slot])
    return f"{miscrit_name} [{elements}] HP {hp_cur}/{hp_max}"


def _print_team_roster(
    battle_state: BattleState,
    tables: LookupTables,
    player_idx: int,
    label: str,
) -> None:
    print(label)
    for slot in range(AMOUNT_OF_MISCRITS):
        mid = int(battle_state.miscrit_ids[player_idx, slot])
        if mid < 0:
            continue
        miscrit_name = f"id={mid}"
        if mid in tables.repo.by_id and tables.repo.by_id[mid].name:
            miscrit_name = str(tables.repo.by_id[mid].name)
        element_1 = _element_code_to_name(int(battle_state.element_1_code[player_idx, slot]))
        element_2 = _element_code_to_name(int(battle_state.element_2_code[player_idx, slot]))
        if element_2 == "None" or element_2 == element_1:
            elements = element_1
        else:
            elements = f"{element_1}/{element_2}"
        marker = " (active)" if slot == ACTIVE_SLOT_INDEX else ""
        hp_cur = int(battle_state.current_hp[player_idx, slot])
        hp_max = int(battle_state.max_hp[player_idx, slot])
        print(f"  slot={slot} {miscrit_name} [{elements}] HP {hp_cur}/{hp_max}{marker}")


def _print_switch_candidates(
    battle_state: BattleState,
    tables: LookupTables,
    player_idx: int,
    label: str,
) -> None:
    print(label)
    found = False
    for slot in range(1, AMOUNT_OF_MISCRITS):
        if not allow_switch(battle_state, player_idx, slot):
            continue
        mid = int(battle_state.miscrit_ids[player_idx, slot])
        if mid < 0:
            continue
        found = True
        miscrit_name = f"id={mid}"
        if mid in tables.repo.by_id and tables.repo.by_id[mid].name:
            miscrit_name = str(tables.repo.by_id[mid].name)
        element_1 = _element_code_to_name(int(battle_state.element_1_code[player_idx, slot]))
        element_2 = _element_code_to_name(int(battle_state.element_2_code[player_idx, slot]))
        if element_2 == "None" or element_2 == element_1:
            elements = element_1
        else:
            elements = f"{element_1}/{element_2}"
        base_spd = int(battle_state.spd[player_idx, slot])
        spd_buff = int(battle_state.status.buff_spd[player_idx, slot])
        eff_spd = base_spd + spd_buff
        print(
            f"  slot={slot} {miscrit_name} [{elements}] "
            f"spd={base_spd}({spd_buff:+d})=>{eff_spd}"
        )
    if not found:
        print("  none")


def _status_snapshot_for_player(battle_state: BattleState, player_idx: int) -> dict[str, int]:
    slot = ACTIVE_SLOT_INDEX
    st = battle_state.status
    return {
        "ethereal": int(st.ethereal[player_idx, slot]),
        "confuse": int(st.confuse[player_idx, slot]),
        "sleep": int(st.sleep[player_idx, slot]),
        "paralyze": int(st.paralyze[player_idx, slot]),
        "poison_power": int(np.sum(st.poison_power[player_idx, slot])),
        "poison_duration": int(np.sum(st.poison_duration[player_idx, slot])),
        "poison_stacks": int(np.count_nonzero(st.poison_duration[player_idx, slot] > 0)),
        "dot_power": int(np.sum(st.dot_power[player_idx, slot])),
        "dot_duration": int(np.sum(st.dot_duration[player_idx, slot])),
        "dot_stacks": int(np.count_nonzero(st.dot_duration[player_idx, slot] > 0)),
        "hot_power": int(st.hot_power[player_idx, slot]),
        "hot_duration": int(st.hot_duration[player_idx, slot]),
        "bleed_damage": int(st.bleed_damage[player_idx, slot]),
        "bleed_duration": int(st.bleed_duration[player_idx, slot]),
        "switch_curse_damage": int(st.switch_curse_damage[player_idx, slot]),
        "switch_curse_duration": int(st.switch_curse_duration[player_idx, slot]),
        "disease_damage": int(st.disease_damage[player_idx, slot]),
        "disease_duration": int(st.disease_duration[player_idx, slot]),
        "block_amount": int(st.block_amount[player_idx, slot]),
        "barbed_stacks": int(st.barbed_stacks[player_idx, slot]),
        "bot_power_self": int(st.bot_power_self[player_idx, slot]),
        "bot_duration": int(st.bot_duration[player_idx, slot]),
        "buff_ea": int(st.buff_ea[player_idx, slot]),
        "buff_pa": int(st.buff_pa[player_idx, slot]),
        "buff_ed": int(st.buff_ed[player_idx, slot]),
        "buff_pd": int(st.buff_pd[player_idx, slot]),
        "buff_spd": int(st.buff_spd[player_idx, slot]),
        "buff_acc": int(st.buff_acc[player_idx, slot]),
    }


def _print_status_changes(label: str, before: dict[str, int], after: dict[str, int]) -> None:
    changes = []
    for key in after:
        if after[key] != before[key]:
            changes.append((key, before[key], after[key]))
    if not changes:
        return
    print(label)
    for key, prev, curr in changes:
        print(f"  {key}: {prev} -> {curr}")


def _find_ready_slot_for_ability_id(
    battle_state: BattleState,
    player_idx: int,
    ability_id: int,
) -> int:
    if ability_id < 0:
        return -1
    for ability_idx in range(MAX_ABILITIES_PER_MISCRIT):
        if int(battle_state.ability_ids[player_idx, ACTIVE_SLOT_INDEX, ability_idx]) != ability_id:
            continue
        if int(battle_state.ability_cooldowns[player_idx, ACTIVE_SLOT_INDEX, ability_idx]) > 0:
            continue
        return ability_idx + 1
    return -1


def _effective_active_speed(battle_state: BattleState, player_idx: int) -> int:
    return int(
        battle_state.spd[player_idx, ACTIVE_SLOT_INDEX]
        + battle_state.status.buff_spd[player_idx, ACTIVE_SLOT_INDEX]
    )


def _print_speed_state(battle_state: BattleState, label: str) -> None:
    p1_base = int(battle_state.spd[PLAYER_ONE_INDEX, ACTIVE_SLOT_INDEX])
    p2_base = int(battle_state.spd[PLAYER_TWO_INDEX, ACTIVE_SLOT_INDEX])
    p1_buff = int(battle_state.status.buff_spd[PLAYER_ONE_INDEX, ACTIVE_SLOT_INDEX])
    p2_buff = int(battle_state.status.buff_spd[PLAYER_TWO_INDEX, ACTIVE_SLOT_INDEX])
    p1_eff = _effective_active_speed(battle_state, PLAYER_ONE_INDEX)
    p2_eff = _effective_active_speed(battle_state, PLAYER_TWO_INDEX)
    print(
        f"{label} "
        f"P1_spd={p1_base}({p1_buff:+d})=>{p1_eff} "
        f"P2_spd={p2_base}({p2_buff:+d})=>{p2_eff} "
        f"speed_adv={int(battle_state.speed_advantage)} "
        f"on_move={int(battle_state.player_on_the_move)}"
    )


def _apply_switch_like_speed_rule(
    battle_state: BattleState,
    switched_player_idx: int,
    other_player_idx: int,
    speed_before_switched: int,
    speed_after_switched: int,
    speed_after_other: int,
    switched_had_speed_advantage_before: bool,
) -> tuple[int | None, int | None]:
    if not switched_had_speed_advantage_before:
        return (None, None)

    # Faster switch with speed advantage => switched player gets immediate second move, then passes advantage.
    if speed_after_switched > speed_before_switched and speed_after_switched > speed_after_other:
        battle_state.speed_advantage = np.int16(other_player_idx)
        return (switched_player_idx, None)

    # Slower switch with speed advantage (at least 20% slower) =>
    # opponent gets immediate second move, then advantage returns.
    if speed_after_switched * 100 <= speed_before_switched * 80:
        battle_state.speed_advantage = np.int16(other_player_idx)
        return (other_player_idx, switched_player_idx)

    return (None, None)


def _apply_post_move_speed_rules(
    battle_state: BattleState,
    actor_idx: int,
    action_kind: str,
    actor_speed_before: int,
    enemy_speed_before: int,
    actor_speed_after: int,
    enemy_speed_after: int,
    actor_had_speed_advantage_before: bool,
) -> tuple[int | None, int | None]:
    enemy_idx = (actor_idx + 1) % NUMBER_OF_PLAYERS
    forced_second_actor: int | None = None
    restore_speed_adv_after_second: int | None = None

    # Rule 1: speed advantage holder buffs speed above enemy => immediate second move and pass advantage.
    if (
        action_kind == "ability"
        and actor_had_speed_advantage_before
        and actor_speed_before <= enemy_speed_before
        and actor_speed_after > enemy_speed_after
    ):
        battle_state.speed_advantage = np.int16(enemy_idx)
        forced_second_actor = actor_idx

    # Rule 2/3 for explicit switch action.
    if action_kind == "switch":
        forced, restore = _apply_switch_like_speed_rule(
            battle_state,
            actor_idx,
            enemy_idx,
            actor_speed_before,
            actor_speed_after,
            enemy_speed_after,
            actor_had_speed_advantage_before,
        )
        if forced is not None:
            forced_second_actor = forced
            restore_speed_adv_after_second = restore

    # Rule 5: if speed is lowered below enemy and enemy has speed advantage => enemy gets immediate second move.
    if (
        actor_speed_before >= enemy_speed_before
        and actor_speed_after < enemy_speed_after
        and int(battle_state.speed_advantage) == enemy_idx
    ):
        forced_second_actor = enemy_idx

    return (forced_second_actor, restore_speed_adv_after_second)


def resolve_round_effects(battle_state: BattleState) -> None:
    (
        p1_barbed_damage,
        p1_bleed_damage,
        p1_switch_curse_damage,
        p1_disease_damage,
        p1_poison_damage,
        p1_dot_damage,
        p1_effect_damage,
    ) = get_effects_damage_breakdown(battle_state, PLAYER_ONE_INDEX)
    (
        p2_barbed_damage,
        p2_bleed_damage,
        p2_switch_curse_damage,
        p2_disease_damage,
        p2_poison_damage,
        p2_dot_damage,
        p2_effect_damage,
    ) = get_effects_damage_breakdown(battle_state, PLAYER_TWO_INDEX)

    if p1_effect_damage > 0:
        battle_state.current_hp[PLAYER_ONE_INDEX, ACTIVE_SLOT_INDEX] = max(
            0,
            battle_state.current_hp[PLAYER_ONE_INDEX, ACTIVE_SLOT_INDEX] - p1_effect_damage,
        )
    if p2_effect_damage > 0:
        battle_state.current_hp[PLAYER_TWO_INDEX, ACTIVE_SLOT_INDEX] = max(
            0,
            battle_state.current_hp[PLAYER_TWO_INDEX, ACTIVE_SLOT_INDEX] - p2_effect_damage,
        )

    p1_breakdown = {
        "barbed": p1_barbed_damage,
        "bleed": p1_bleed_damage,
        "switch_curse": p1_switch_curse_damage,
        "disease": p1_disease_damage,
        "poison": p1_poison_damage,
        "dot": p1_dot_damage,
    }
    p2_breakdown = {
        "barbed": p2_barbed_damage,
        "bleed": p2_bleed_damage,
        "switch_curse": p2_switch_curse_damage,
        "disease": p2_disease_damage,
        "poison": p2_poison_damage,
        "dot": p2_dot_damage,
    }
    non_zero_p1 = {k: v for k, v in p1_breakdown.items() if v > 0}
    non_zero_p2 = {k: v for k, v in p2_breakdown.items() if v > 0}

    if non_zero_p1:
        print("  effects on Player:")
        for key, value in non_zero_p1.items():
            print(f"    {key}={value}")
    if non_zero_p2:
        print("  effects on Baseline:")
        for key, value in non_zero_p2.items():
            print(f"    {key}={value}")
    if not non_zero_p1 and not non_zero_p2:
        print("  no round effect damage")

    shift_left_if_active_fainted(battle_state, PLAYER_ONE_INDEX)
    shift_left_if_active_fainted(battle_state, PLAYER_TWO_INDEX)

    tick_end_of_move_effect_durations(battle_state, PLAYER_ONE_INDEX)
    tick_end_of_move_effect_durations(battle_state, PLAYER_TWO_INDEX)


def run_simulation() -> None:
    tables = initialize_simulation_tables(include_debug_strings=True)
    packs = get_random_miscrit_packs(
        tables.repo,
        num_packs=NUMBER_OF_PLAYERS,
        pack_size=AMOUNT_OF_MISCRITS,
        pack_points=PACK_POINTS,
    )

    # Force player 1 first miscrit to Skelepup if available.
    skelepup = tables.repo.by_name.get("skelepup")
    if skelepup is not None and len(packs) > 0 and len(packs[0]) > 0:
        packs[0][0] = skelepup

    battle_state = initialize_battle_state_from_packs(tables, packs)
    initialize_game_state(battle_state)

    print("\n==================== GAME START ====================")
    _print_speed_state(battle_state, "SPEED_INIT")

    round_index = 1
    while True:
        if not player_has_alive_miscrit(battle_state, PLAYER_ONE_INDEX):
            print("\nWinner: Player 2")
            break
        if not player_has_alive_miscrit(battle_state, PLAYER_TWO_INDEX):
            print("\nWinner: Player 1")
            break

        print(f"\n==================== ROUND {round_index} ====================")
        _print_speed_state(battle_state, "ROUND_START")
        _print_switch_candidates(battle_state, tables, PLAYER_ONE_INDEX, "YOU_SWITCH_OPTIONS:")
        _print_switch_candidates(battle_state, tables, PLAYER_TWO_INDEX, "ENEMY_SWITCH_OPTIONS:")

        first_actor = int(battle_state.player_on_the_move)
        actors = [first_actor, (first_actor + 1) % NUMBER_OF_PLAYERS]
        restore_speed_adv_after_second: int | None = None

        for move_idx in range(2):
            if not player_has_alive_miscrit(battle_state, PLAYER_ONE_INDEX):
                break
            if not player_has_alive_miscrit(battle_state, PLAYER_TWO_INDEX):
                break

            current_player = int(actors[move_idx])
            battle_state.player_on_the_move = np.int8(current_player)
            enemy_player = (current_player + 1) % NUMBER_OF_PLAYERS
            actor_label = "Player" if current_player == PLAYER_ONE_INDEX else "Baseline Model"
            print(f"\n----- ROUND {round_index} MOVE {move_idx + 1}: {actor_label} -----")
            _print_speed_state(battle_state, "MOVE_PRE")

            speed_before = {
                PLAYER_ONE_INDEX: _effective_active_speed(battle_state, PLAYER_ONE_INDEX),
                PLAYER_TWO_INDEX: _effective_active_speed(battle_state, PLAYER_TWO_INDEX),
            }
            active_id_before = {
                PLAYER_ONE_INDEX: int(battle_state.miscrit_ids[PLAYER_ONE_INDEX, ACTIVE_SLOT_INDEX]),
                PLAYER_TWO_INDEX: int(battle_state.miscrit_ids[PLAYER_TWO_INDEX, ACTIVE_SLOT_INDEX]),
            }
            had_adv_before = {
                PLAYER_ONE_INDEX: int(battle_state.speed_advantage) == PLAYER_ONE_INDEX,
                PLAYER_TWO_INDEX: int(battle_state.speed_advantage) == PLAYER_TWO_INDEX,
            }

            action_kind = ""
            moved = False
            selected_slot = -1

            if current_player == PLAYER_ONE_INDEX:
                print("Choose ability slot (1-12) for your active Miscrit.")
                print("Or switch using: s <slot>   example: s 2")
                print("Available slots:")
                for slot_idx in range(MAX_ABILITIES_PER_MISCRIT):
                    aid = battle_state.ability_ids[current_player, ACTIVE_SLOT_INDEX, slot_idx]
                    if aid < 0:
                        continue
                    ability_name = ""
                    if (
                        tables.abilities.name_by_id is not None
                        and aid < len(tables.abilities.name_by_id)
                        and isinstance(tables.abilities.name_by_id[aid], str)
                    ):
                        ability_name = tables.abilities.name_by_id[aid]
                    ability_type_name = ability_type_for_id(tables.abilities, aid).name
                    cd_remaining = int(
                        battle_state.ability_cooldowns[current_player, ACTIVE_SLOT_INDEX, slot_idx]
                    )
                    print(
                        f"  slot={slot_idx + 1} id={aid} type={ability_type_name} "
                        f"name={ability_name} cooldown={cd_remaining}"
                    )

                while True:
                    user_input = input("slot (or q to quit): ").strip().lower()
                    if user_input == "q":
                        print("Game aborted by user.")
                        return
                    if user_input.startswith("s"):
                        parts = user_input.split()
                        target_slot = -1
                        if len(parts) == 2 and parts[1].isdigit():
                            target_slot = int(parts[1])
                        elif len(user_input) > 1 and user_input[1:].isdigit():
                            target_slot = int(user_input[1:])
                        if target_slot <= 0 or target_slot >= AMOUNT_OF_MISCRITS:
                            print(f"Invalid switch slot. Use 1..{AMOUNT_OF_MISCRITS - 1}.")
                            continue
                        moved = switch_miscrit(battle_state, target_slot)
                        if moved:
                            action_kind = "switch"
                            print(f"You switched to slot {target_slot}.")
                            break
                        print("Switch failed for this slot.")
                        continue
                    if not user_input.isdigit():
                        print("Invalid input, enter a number 1..12.")
                        continue
                    selected_slot = int(user_input)
                    if selected_slot < 1 or selected_slot > MAX_ABILITIES_PER_MISCRIT:
                        print("Slot out of range, choose 1..12.")
                        continue
                    selected_ability_id = battle_state.ability_ids[current_player, ACTIVE_SLOT_INDEX, selected_slot - 1]
                    if selected_ability_id < 0:
                        print("That slot is empty, choose another.")
                        continue
                    selected_ability_cooldown = int(
                        battle_state.ability_cooldowns[current_player, ACTIVE_SLOT_INDEX, selected_slot - 1]
                    )
                    if selected_ability_cooldown > 0:
                        print(f"That slot is on cooldown for {selected_ability_cooldown} more turn(s).")
                        continue
                    moved = players_move(battle_state, tables, selected_slot)
                    action_kind = "ability"
                    break
            else:
                chosen_ability_id = decide_baseline_move_ability_id(battle_state, tables)
                selected_slot = _find_ready_slot_for_ability_id(
                    battle_state,
                    current_player,
                    chosen_ability_id,
                )
                if selected_slot < 0:
                    print("Baseline model has no usable ability this move.")
                    moved = False
                else:
                    ability_name = ""
                    if (
                        tables.abilities.name_by_id is not None
                        and chosen_ability_id < len(tables.abilities.name_by_id)
                        and isinstance(tables.abilities.name_by_id[chosen_ability_id], str)
                    ):
                        ability_name = tables.abilities.name_by_id[chosen_ability_id]
                    print(
                        f"Baseline model selected: slot={selected_slot} "
                        f"ability_id={chosen_ability_id} name={ability_name}"
                    )
                    moved = players_move(battle_state, tables, selected_slot)
                    action_kind = "ability"

            if not moved:
                print("Move failed or unavailable.")
                continue

            speed_after = {
                PLAYER_ONE_INDEX: _effective_active_speed(battle_state, PLAYER_ONE_INDEX),
                PLAYER_TWO_INDEX: _effective_active_speed(battle_state, PLAYER_TWO_INDEX),
            }
            active_id_after = {
                PLAYER_ONE_INDEX: int(battle_state.miscrit_ids[PLAYER_ONE_INDEX, ACTIVE_SLOT_INDEX]),
                PLAYER_TWO_INDEX: int(battle_state.miscrit_ids[PLAYER_TWO_INDEX, ACTIVE_SLOT_INDEX]),
            }

            forced_second_actor, restore_adv = _apply_post_move_speed_rules(
                battle_state,
                current_player,
                action_kind,
                speed_before[current_player],
                speed_before[enemy_player],
                speed_after[current_player],
                speed_after[enemy_player],
                had_adv_before[current_player],
            )

            # Rule 4: death-caused active replacement follows switch rules.
            for pidx in (PLAYER_ONE_INDEX, PLAYER_TWO_INDEX):
                if active_id_before[pidx] == active_id_after[pidx]:
                    continue
                other = (pidx + 1) % NUMBER_OF_PLAYERS
                forced_from_death, restore_from_death = _apply_switch_like_speed_rule(
                    battle_state,
                    pidx,
                    other,
                    speed_before[pidx],
                    speed_after[pidx],
                    speed_after[other],
                    had_adv_before[pidx],
                )
                if forced_second_actor is None and forced_from_death is not None:
                    forced_second_actor = forced_from_death
                if restore_adv is None and restore_from_death is not None:
                    restore_adv = restore_from_death

            if move_idx == 0 and forced_second_actor is not None:
                actors[1] = int(forced_second_actor)
                restore_speed_adv_after_second = restore_adv
                print(f"double-turn trigger: second move actor becomes player_index={actors[1]}")
            _print_speed_state(battle_state, "MOVE_POST")

        resolve_round_effects(battle_state)

        if restore_speed_adv_after_second is not None:
            battle_state.speed_advantage = np.int16(restore_speed_adv_after_second)
            _print_speed_state(
                battle_state,
                f"SPEED_ADV_RESTORED->{restore_speed_adv_after_second}",
            )

        second_actor = int(actors[1])
        next_actor = (second_actor + 1) % NUMBER_OF_PLAYERS
        battle_state.player_on_the_move = np.int8(next_actor)
        _print_speed_state(
            battle_state,
            f"ROUND_END next_first_actor={next_actor}",
        )
        round_index += 1

    print("===================== GAME OVER =====================")
def players_move(
    battle_state: BattleState,
    tables: LookupTables,
    selected_ability_slot: int,
) -> bool:
    attacker_idx = battle_state.player_on_the_move
    defender_idx = (attacker_idx + 1) % NUMBER_OF_PLAYERS

    if selected_ability_slot < 1 or selected_ability_slot > MAX_ABILITIES_PER_MISCRIT:
        print("invalid selected_ability_slot, expected 1..12")
        return False

    selected_ability_id = battle_state.ability_ids[
        attacker_idx,
        ACTIVE_SLOT_INDEX,
        selected_ability_slot - 1,
    ]
    if selected_ability_id < 0:
        print("selected ability slot is empty")
        return False
    selected_ability_cooldown = int(
        battle_state.ability_cooldowns[attacker_idx, ACTIVE_SLOT_INDEX, selected_ability_slot - 1]
    )
    if selected_ability_cooldown > 0:
        print(f"selected ability is on cooldown: {selected_ability_cooldown} turn(s) remaining")
        return False

    ability_name = ""
    if (
        tables.abilities.name_by_id is not None
        and selected_ability_id < len(tables.abilities.name_by_id)
        and isinstance(tables.abilities.name_by_id[selected_ability_id], str)
    ):
        ability_name = tables.abilities.name_by_id[selected_ability_id]

    use_ability(
        battle_state,
        attacker_idx,
        defender_idx,
        selected_ability_id,
        tables,
    )
    # Cooldown update order by request:
    # 1) decrease all ability cooldowns by 1, 2) set cooldown for just-used ability.
    decrement_ability_cooldowns_for_active_miscrit(battle_state, attacker_idx)
    set_used_ability_cooldown(battle_state, tables, attacker_idx, selected_ability_slot)

    shift_left_if_active_fainted(battle_state, defender_idx)
    shift_left_if_active_fainted(battle_state, attacker_idx)
    return True




if __name__ == "__main__":
    run_simulation()
