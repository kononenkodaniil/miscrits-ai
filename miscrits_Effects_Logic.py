from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

import numpy as np

from miscrits_lookup_tables import (
    I16_MISSING,
    AbilityLookup,
    EffectLookup,
    EffectType,
    TargetType,
    effect_target_for_effect_id,
    effect_type_for_effect_id,
)

if TYPE_CHECKING:
    from miscrits_simulations import BattleState


NUMBER_OF_PLAYERS = 2
ACTIVE_SLOT_INDEX = 0
SOURCE_ID_MISSING = -1


def apply_sleep(
    battle_state: BattleState,
    target_player_idx: int,
    sleep_turns: int,
    sleep_immunity_turns: int,
) -> None:
    if battle_state.status.sleep_immunity[target_player_idx, ACTIVE_SLOT_INDEX] > 0:
        return

    battle_state.status.sleep[target_player_idx, ACTIVE_SLOT_INDEX] = np.uint8(sleep_turns)
    apply_sleep_immunity(battle_state, target_player_idx, sleep_immunity_turns)


def apply_confuse(
    battle_state: BattleState,
    target_player_idx: int,
    confuse_turns: int,
    confuse_immunity_turns: int,
) -> None:
    if battle_state.status.confuse_immunity[target_player_idx, ACTIVE_SLOT_INDEX] > 0:
        return

    battle_state.status.confuse[target_player_idx, ACTIVE_SLOT_INDEX] = np.uint8(confuse_turns)
    apply_confuse_immunity(battle_state, target_player_idx, confuse_immunity_turns)


def apply_paralyze(
    battle_state: BattleState,
    target_player_idx: int,
    paralyze_turns: int,
    paralyze_immunity_turns: int,
) -> None:
    if battle_state.status.paralyze_immunity[target_player_idx, ACTIVE_SLOT_INDEX] > 0:
        return

    battle_state.status.paralyze[target_player_idx, ACTIVE_SLOT_INDEX] = np.uint8(paralyze_turns)
    apply_paralyze_immunity(battle_state, target_player_idx, paralyze_immunity_turns)


def apply_confuse_immunity(
    battle_state: BattleState,
    target_player_idx: int,
    confuse_immunity_turns: int,
) -> None:
    if confuse_immunity_turns <= 0:
        return
    battle_state.status.confuse_immunity[target_player_idx, ACTIVE_SLOT_INDEX] = np.uint8(
        max(
            battle_state.status.confuse_immunity[target_player_idx, ACTIVE_SLOT_INDEX],
            confuse_immunity_turns,
        )
    )


def apply_sleep_immunity(
    battle_state: BattleState,
    target_player_idx: int,
    sleep_immunity_turns: int,
) -> None:
    if sleep_immunity_turns <= 0:
        return
    battle_state.status.sleep_immunity[target_player_idx, ACTIVE_SLOT_INDEX] = np.uint8(
        max(
            battle_state.status.sleep_immunity[target_player_idx, ACTIVE_SLOT_INDEX],
            sleep_immunity_turns,
        )
    )


def apply_paralyze_immunity(
    battle_state: BattleState,
    target_player_idx: int,
    paralyze_immunity_turns: int,
) -> None:
    if paralyze_immunity_turns <= 0:
        return
    battle_state.status.paralyze_immunity[target_player_idx, ACTIVE_SLOT_INDEX] = np.uint8(
        max(
            battle_state.status.paralyze_immunity[target_player_idx, ACTIVE_SLOT_INDEX],
            paralyze_immunity_turns,
        )
    )


def apply_anti_heal_immunity(
    battle_state: BattleState,
    target_player_idx: int,
    anti_heal_immunity_turns: int,
) -> None:
    if anti_heal_immunity_turns <= 0:
        return
    battle_state.status.anti_heal_immunity[target_player_idx, ACTIVE_SLOT_INDEX] = np.uint8(
        max(
            battle_state.status.anti_heal_immunity[target_player_idx, ACTIVE_SLOT_INDEX],
            anti_heal_immunity_turns,
        )
    )


def apply_ethereal(battle_state: BattleState, target_player_idx: int, ethereal_turns: int) -> None:
    battle_state.status.ethereal[target_player_idx, ACTIVE_SLOT_INDEX] = np.uint8(ethereal_turns)

# TODO: Add correct logic for anti heal so the immunity is accepted from parameter
def apply_anti_heal(battle_state: BattleState, target_player_idx: int, anti_heal_turns: int) -> None:
    if battle_state.status.anti_heal_immunity[target_player_idx, ACTIVE_SLOT_INDEX] > 0:
        return
    apply_anti_heal_immunity(battle_state, target_player_idx, anti_heal_turns)


def _set_stacked_effect_entry(
    power_row: np.ndarray,
    duration_row: np.ndarray,
    source_ability_row: np.ndarray,
    source_miscrit_row: np.ndarray,
    effect_power: int,
    effect_duration: int,
    source_ability_id: int,
    source_miscrit_id: int,
) -> None:
    if effect_duration <= 0:
        return

    source_ability_id = int(source_ability_id)
    source_miscrit_id = int(source_miscrit_id)

    # Same source tuple refreshes/replaces that exact stack.
    for idx in range(duration_row.shape[0]):
        if (
            int(duration_row[idx]) > 0
            and int(source_ability_row[idx]) == source_ability_id
            and int(source_miscrit_row[idx]) == source_miscrit_id
        ):
            power_row[idx] = np.int16(effect_power)
            duration_row[idx] = np.uint8(effect_duration)
            return

    # New source tuple gets its own stack (first free slot).
    for idx in range(duration_row.shape[0]):
        if int(duration_row[idx]) > 0:
            continue
        power_row[idx] = np.int16(effect_power)
        duration_row[idx] = np.uint8(effect_duration)
        source_ability_row[idx] = np.int16(source_ability_id)
        source_miscrit_row[idx] = np.int16(source_miscrit_id)
        return


def _clear_stacked_effect_for_active(
    power_stacks: np.ndarray,
    duration_stacks: np.ndarray,
    source_ability_stacks: np.ndarray,
    source_miscrit_stacks: np.ndarray,
    player_idx: int,
) -> None:
    power_stacks[player_idx, ACTIVE_SLOT_INDEX, :] = 0
    duration_stacks[player_idx, ACTIVE_SLOT_INDEX, :] = 0
    source_ability_stacks[player_idx, ACTIVE_SLOT_INDEX, :] = SOURCE_ID_MISSING
    source_miscrit_stacks[player_idx, ACTIVE_SLOT_INDEX, :] = SOURCE_ID_MISSING


def _sum_active_stacked_power(
    power_row: np.ndarray,
    duration_row: np.ndarray,
) -> int:
    return int(np.sum(power_row[duration_row > 0]))


def apply_poison(
    battle_state: BattleState,
    target_player_idx: int,
    poison_power: int,
    poison_duration: int,
    source_ability_id: int = SOURCE_ID_MISSING,
    source_miscrit_id: int = SOURCE_ID_MISSING,
) -> None:
    power_row = battle_state.status.poison_power[target_player_idx, ACTIVE_SLOT_INDEX]
    duration_row = battle_state.status.poison_duration[target_player_idx, ACTIVE_SLOT_INDEX]
    source_ability_row = battle_state.status.poison_source_ability_id[target_player_idx, ACTIVE_SLOT_INDEX]
    source_miscrit_row = battle_state.status.poison_source_miscrit_id[target_player_idx, ACTIVE_SLOT_INDEX]
    _set_stacked_effect_entry(
        power_row,
        duration_row,
        source_ability_row,
        source_miscrit_row,
        poison_power,
        poison_duration,
        source_ability_id,
        source_miscrit_id,
    )

def apply_bleed(battle_state: BattleState, target_player_idx: int, bleed_duration: int) -> None:
    battle_state.status.bleed_duration[target_player_idx, ACTIVE_SLOT_INDEX] += np.int16(bleed_duration)


def apply_hot(battle_state: BattleState, target_player_idx: int, hot_power: int, hot_duration: int) -> None:
    battle_state.status.hot_power[target_player_idx, ACTIVE_SLOT_INDEX] = np.int16(hot_power)
    battle_state.status.hot_duration[target_player_idx, ACTIVE_SLOT_INDEX] = np.int16(hot_duration)


def apply_bot(
    battle_state: BattleState,
    target_player_idx: int,
    bot_power_self: int,
    bot_keys_mask: int,
    bot_duration: int,
) -> None:
    battle_state.status.bot_power_self[target_player_idx, ACTIVE_SLOT_INDEX] = np.int16(bot_power_self)
    battle_state.status.bot_keys_mask[target_player_idx, ACTIVE_SLOT_INDEX] = np.uint8(bot_keys_mask)
    battle_state.status.bot_duration[target_player_idx, ACTIVE_SLOT_INDEX] = np.uint8(bot_duration)


def _lookup_i16_to_int(value: int) -> int:
    iv = int(value)
    if iv == I16_MISSING:
        return 0
    return iv


def apply_elemental_weakness_removal(
    battle_state: BattleState,
    target_player_idx: int,
    turns: int,
) -> None:
    battle_state.status.elemental_weakness_removed[target_player_idx, ACTIVE_SLOT_INDEX] = True


def apply_buff(
    battle_state: BattleState,
    target_player_idx: int,
    buff_ea: int,
    buff_pa: int,
    buff_ed: int,
    buff_pd: int,
    buff_spd: int,
    buff_acc: int,
) -> None:
    battle_state.status.buff_ea[target_player_idx, ACTIVE_SLOT_INDEX] += np.int16(buff_ea)
    battle_state.status.buff_pa[target_player_idx, ACTIVE_SLOT_INDEX] += np.int16(buff_pa)
    battle_state.status.buff_ed[target_player_idx, ACTIVE_SLOT_INDEX] += np.int16(buff_ed)
    battle_state.status.buff_pd[target_player_idx, ACTIVE_SLOT_INDEX] += np.int16(buff_pd)
    battle_state.status.buff_spd[target_player_idx, ACTIVE_SLOT_INDEX] += np.int16(buff_spd)
    battle_state.status.buff_acc[target_player_idx, ACTIVE_SLOT_INDEX] += np.int16(buff_acc)


def apply_switch_curse(
    battle_state: BattleState,
    target_player_idx: int,
    duration: int,
) -> None:
    
    battle_state.status.switch_curse_duration[target_player_idx, ACTIVE_SLOT_INDEX] = max(np.int16(duration), battle_state.status.switch_curse_duration[target_player_idx, ACTIVE_SLOT_INDEX])


def apply_disease(
    battle_state: BattleState,
    target_player_idx: int,
    duration: int,
    damage: int = 0,
) -> None:
    battle_state.status.disease_duration[target_player_idx, ACTIVE_SLOT_INDEX] += np.int16(duration)


def apply_dot(
    battle_state: BattleState,
    target_player_idx: int,
    dot_power: int,
    dot_duration: int,
    source_ability_id: int = SOURCE_ID_MISSING,
    source_miscrit_id: int = SOURCE_ID_MISSING,
) -> None:
    power_row = battle_state.status.dot_power[target_player_idx, ACTIVE_SLOT_INDEX]
    duration_row = battle_state.status.dot_duration[target_player_idx, ACTIVE_SLOT_INDEX]
    source_ability_row = battle_state.status.dot_source_ability_id[target_player_idx, ACTIVE_SLOT_INDEX]
    source_miscrit_row = battle_state.status.dot_source_miscrit_id[target_player_idx, ACTIVE_SLOT_INDEX]
    _set_stacked_effect_entry(
        power_row,
        duration_row,
        source_ability_row,
        source_miscrit_row,
        dot_power,
        dot_duration,
        source_ability_id,
        source_miscrit_id,
    )


def apply_barbed(
    battle_state: BattleState,
    target_player_idx: int,
    barbed_stacks: int,
) -> None:
    if barbed_stacks <= 0:
        return
    battle_state.status.barbed_stacks[target_player_idx, ACTIVE_SLOT_INDEX] = np.int16(
        max(
            battle_state.status.barbed_stacks[target_player_idx, ACTIVE_SLOT_INDEX],
            barbed_stacks,
        )
    )


def apply_block(
    battle_state: BattleState,
    target_player_idx: int,
    block_amount: int,
) -> None:
    if block_amount <= 0:
        return
    battle_state.status.block_amount[target_player_idx, ACTIVE_SLOT_INDEX] = np.int16(
        max(
            battle_state.status.block_amount[target_player_idx, ACTIVE_SLOT_INDEX],
            block_amount,
        )
    )


def apply_heal(
    battle_state: BattleState,
    target_player_idx: int,
    hp_delta: int,
) -> int:
    if hp_delta > 0:
        battle_state.status.bleed_damage[target_player_idx, ACTIVE_SLOT_INDEX] = 0
        battle_state.status.bleed_duration[target_player_idx, ACTIVE_SLOT_INDEX] = 0
        battle_state.status.disease_damage[target_player_idx, ACTIVE_SLOT_INDEX] = 0
        battle_state.status.disease_duration[target_player_idx, ACTIVE_SLOT_INDEX] = 0

    current_hp = battle_state.current_hp[target_player_idx, ACTIVE_SLOT_INDEX]
    max_hp = battle_state.max_hp[target_player_idx, ACTIVE_SLOT_INDEX]
    new_hp = max(0, min(max_hp, current_hp + hp_delta))
    battle_state.current_hp[target_player_idx, ACTIVE_SLOT_INDEX] = np.int16(new_hp)
    return new_hp - current_hp


def apply_life_steal(
    battle_state: BattleState,
    attacker_player_idx: int,
    defender_player_idx: int,
    steal_amount: int,
) -> int:
    if steal_amount <= 0:
        return 0
    defender_hp_before = battle_state.current_hp[defender_player_idx, ACTIVE_SLOT_INDEX]
    apply_heal(battle_state, defender_player_idx, -steal_amount)
    defender_hp_after = battle_state.current_hp[defender_player_idx, ACTIVE_SLOT_INDEX]
    stolen = defender_hp_before - defender_hp_after
    if stolen <= 0:
        return 0
    apply_heal(battle_state, attacker_player_idx, stolen)
    return stolen


def apply_stats_steal(
    battle_state: BattleState,
    attacker_player_idx: int,
    defender_player_idx: int,
    amount: int,
) -> None:
    apply_buff(
        battle_state,
        attacker_player_idx,
        amount,
        amount,
        amount,
        amount,
        amount,
        amount,
    )
    apply_buff(
        battle_state,
        defender_player_idx,
        -amount,
        -amount,
        -amount,
        -amount,
        -amount,
        -amount,
    )


def apply_stats_chaos(
    battle_state: BattleState,
    target_player_idx: int,
) -> None:
    apply_buff(battle_state, target_player_idx, -5, -5, -5, -5, -5, -5)


def apply_stats_pacific(
    battle_state: BattleState,
    target_player_idx: int,
) -> None:
    apply_buff(battle_state, target_player_idx, 5, 5, 5, 5, 5, 5)


def apply_surprise(
    battle_state: BattleState,
    target_player_idx: int,
) -> None:
    # Equal probability across 5 outcomes.
    outcome = np.random.randint(0, 5)
    if outcome == 0:
        apply_block(battle_state, target_player_idx, block_amount=13)
    elif outcome == 1:
        apply_heal(battle_state, target_player_idx, hp_delta=13)
    elif outcome == 2:
        apply_sleep(
            battle_state,
            target_player_idx,
            sleep_turns=1,
            sleep_immunity_turns=2,
        )
    elif outcome == 3:
        apply_confuse(
            battle_state,
            target_player_idx,
            confuse_turns=1,
            confuse_immunity_turns=2,
        )
    else:
        apply_stats_pacific(battle_state, target_player_idx)


def apply_purge(
    battle_state: BattleState,
    target_player_idx: int,
) -> None:
    battle_state.status.buff_ea[target_player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.buff_pa[target_player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.buff_ed[target_player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.buff_pd[target_player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.buff_spd[target_player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.buff_acc[target_player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.elemental_weakness_removed[target_player_idx, ACTIVE_SLOT_INDEX] = False
    battle_state.status.bot_power_self[target_player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.bot_duration[target_player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.bot_keys_mask[target_player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.ethereal[target_player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.paralyze_immunity[target_player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.anti_heal_immunity[target_player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.confuse_immunity[target_player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.sleep_immunity[target_player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.hot_power[target_player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.hot_duration[target_player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.block_amount[target_player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.barbed_stacks[target_player_idx, ACTIVE_SLOT_INDEX] = 0

def apply_cleanse(
    battle_state: BattleState,
    target_player_idx: int,
) -> None:
    battle_state.status.confuse[target_player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.sleep[target_player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.paralyze[target_player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.poison_power[target_player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.poison_duration[target_player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.poison_source_ability_id[target_player_idx, ACTIVE_SLOT_INDEX] = SOURCE_ID_MISSING
    battle_state.status.poison_source_miscrit_id[target_player_idx, ACTIVE_SLOT_INDEX] = SOURCE_ID_MISSING
    battle_state.status.dot_power[target_player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.dot_duration[target_player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.dot_source_ability_id[target_player_idx, ACTIVE_SLOT_INDEX] = SOURCE_ID_MISSING
    battle_state.status.dot_source_miscrit_id[target_player_idx, ACTIVE_SLOT_INDEX] = SOURCE_ID_MISSING
    battle_state.status.bleed_damage[target_player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.bleed_duration[target_player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.switch_curse_damage[target_player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.switch_curse_duration[target_player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.disease_damage[target_player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.disease_duration[target_player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.block_amount[target_player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.barbed_stacks[target_player_idx, ACTIVE_SLOT_INDEX] = 0


def apply_effect(
    battle_state: BattleState,
    effects_table: EffectLookup,
    effect_id: int,
):
    effect_type = effect_type_for_effect_id(effects_table, effect_id)
    attacker_player_idx = battle_state.player_on_the_move

    target_type = effect_target_for_effect_id(effects_table, effect_id)
    target_is_self = target_type == TargetType.SELF
    target_player_idx = attacker_player_idx if target_is_self else ((attacker_player_idx + 1) % NUMBER_OF_PLAYERS)

    creature_id = int(effects_table.creature_id[effect_id])
    ability_slot = effects_table.ability_slot[effect_id]
    ability_id = int(effects_table.ability_id[effect_id])
    accuracy = effects_table.accuracy[effect_id]
    turns = effects_table.turns[effect_id]
    true_dmg = effects_table.true_dmg[effect_id]
    hp_heal_self = effects_table.hp_heal_self[effect_id]
    hp_heal_foe = effects_table.hp_heal_foe[effect_id]
    dot_ap = effects_table.dot_ap[effect_id]
    additional_attack_ap = effects_table.additional_attack_ap[effect_id]
    block_amount = effects_table.block_amount[effect_id]
    barbed_stacks = effects_table.barbed_stacks[effect_id]
    buff_ea_self = _lookup_i16_to_int(effects_table.buff_ea_self[effect_id])
    buff_pa_self = _lookup_i16_to_int(effects_table.buff_pa_self[effect_id])
    buff_ed_self = _lookup_i16_to_int(effects_table.buff_ed_self[effect_id])
    buff_pd_self = _lookup_i16_to_int(effects_table.buff_pd_self[effect_id])
    buff_spd_self = _lookup_i16_to_int(effects_table.buff_spd_self[effect_id])
    buff_acc_self = _lookup_i16_to_int(effects_table.buff_acc_self[effect_id])
    buff_ea_foe = _lookup_i16_to_int(effects_table.buff_ea_foe[effect_id])
    buff_pa_foe = _lookup_i16_to_int(effects_table.buff_pa_foe[effect_id])
    buff_ed_foe = _lookup_i16_to_int(effects_table.buff_ed_foe[effect_id])
    buff_pd_foe = _lookup_i16_to_int(effects_table.buff_pd_foe[effect_id])
    buff_spd_foe = _lookup_i16_to_int(effects_table.buff_spd_foe[effect_id])
    buff_acc_foe = _lookup_i16_to_int(effects_table.buff_acc_foe[effect_id])

    if target_is_self:
        target_buff_ea = buff_ea_self
        target_buff_pa = buff_pa_self
        target_buff_ed = buff_ed_self
        target_buff_pd = buff_pd_self
        target_buff_spd = buff_spd_self
        target_buff_acc = buff_acc_self
    else:
        target_buff_ea = buff_ea_foe
        target_buff_pa = buff_pa_foe
        target_buff_ed = buff_ed_foe
        target_buff_pd = buff_pd_foe
        target_buff_spd = buff_spd_foe
        target_buff_acc = buff_acc_foe

    players_on_move_index = battle_state.player_on_the_move
    players_accuracy_buff = battle_state.status.buff_acc[players_on_move_index, ACTIVE_SLOT_INDEX]

    total_accuracy = accuracy + players_accuracy_buff

    
    if accuracy < 0:
        total_accuracy = 100
    else:
        total_accuracy = max(0, min(100, accuracy + players_accuracy_buff))
    hit_roll = float(np.random.random() * 100.0)
    if hit_roll >= total_accuracy:
        return False

    if effect_type == EffectType.CI:
        apply_confuse_immunity(
            battle_state,
            target_player_idx,
            confuse_immunity_turns=turns,
        )

    elif effect_type == EffectType.SI:
        apply_sleep_immunity(battle_state, target_player_idx, sleep_immunity_turns=turns)

    elif effect_type == EffectType.PI:
        apply_paralyze_immunity(battle_state, target_player_idx, paralyze_immunity_turns=turns)
    elif effect_type == EffectType.AI:
        apply_anti_heal_immunity(battle_state, target_player_idx, anti_heal_immunity_turns=turns)
    elif effect_type == EffectType.SLEEP:
        apply_sleep(battle_state, target_player_idx, sleep_turns=turns, sleep_immunity_turns=turns + 1)
    elif effect_type == EffectType.CONFUSE:
        apply_confuse(battle_state, target_player_idx, confuse_turns=turns, confuse_immunity_turns=turns + 1)
    elif effect_type == EffectType.PARALYZE:
        apply_paralyze(
            battle_state,
            target_player_idx,
            paralyze_turns=turns,
            paralyze_immunity_turns=turns + 1,
        )
    elif effect_type == EffectType.POISON:
        apply_poison(
            battle_state,
            target_player_idx,
            poison_power=dot_ap,
            poison_duration=turns,
            source_ability_id=ability_id,
            source_miscrit_id=creature_id,
        )
    elif effect_type == EffectType.DOT:
        apply_dot(
            battle_state,
            target_player_idx,
            dot_power=dot_ap,
            dot_duration=turns,
            source_ability_id=ability_id,
            source_miscrit_id=creature_id,
        )
    elif effect_type == EffectType.BLEED:
        apply_bleed(battle_state, target_player_idx, bleed_duration=turns)
    elif effect_type == EffectType.HOT:
        apply_hot(battle_state, target_player_idx, hot_power=dot_ap, hot_duration=turns)
    elif effect_type == EffectType.BOT:
        bot_keys_mask = 0
        bot_power = 0
        if target_buff_ea != 0:
            bot_keys_mask |= (1 << 0)
            if bot_power == 0:
                bot_power = target_buff_ea
        if target_buff_pa != 0:
            bot_keys_mask |= (1 << 1)
            if bot_power == 0:
                bot_power = target_buff_pa
        if target_buff_ed != 0:
            bot_keys_mask |= (1 << 2)
            if bot_power == 0:
                bot_power = target_buff_ed
        if target_buff_pd != 0:
            bot_keys_mask |= (1 << 3)
            if bot_power == 0:
                bot_power = target_buff_pd
        if target_buff_spd != 0:
            bot_keys_mask |= (1 << 4)
            if bot_power == 0:
                bot_power = target_buff_spd
        if target_buff_acc != 0:
            bot_keys_mask |= (1 << 5)
            if bot_power == 0:
                bot_power = target_buff_acc
        apply_bot(
            battle_state,
            target_player_idx,
            bot_power_self=bot_power,
            bot_keys_mask=bot_keys_mask,
            bot_duration=turns,
        )
    elif effect_type == EffectType.BUFF:
        apply_buff(
            battle_state,
            target_player_idx,
            target_buff_ea,
            target_buff_pa,
            target_buff_ed,
            target_buff_pd,
            target_buff_spd,
            target_buff_acc,
        )
    elif effect_type == EffectType.BLOCK:
        apply_block(battle_state, target_player_idx, block_amount=block_amount)
    elif effect_type == EffectType.BARBED:
        apply_barbed(battle_state, target_player_idx, barbed_stacks=barbed_stacks)
    elif effect_type == EffectType.SWITCHCURSE:
        apply_switch_curse(battle_state, target_player_idx, duration=turns)
    elif effect_type == EffectType.DISEASE:
        apply_disease(battle_state, target_player_idx, damage=dot_ap, duration=turns)
    elif effect_type == EffectType.HEAL:
        apply_heal(
            battle_state,
            target_player_idx,
            hp_delta=(hp_heal_self if target_is_self else hp_heal_foe),
        )
    elif effect_type == EffectType.LIFESTEAL:
        apply_life_steal(
            battle_state,
            attacker_player_idx,
            target_player_idx,
            steal_amount=hp_heal_self,
        )
    elif effect_type == EffectType.STATS_STEAL:
        steal_candidates = []
        for value in (
            buff_ea_self, buff_pa_self, buff_ed_self, buff_pd_self, buff_spd_self, buff_acc_self,
            buff_ea_foe, buff_pa_foe, buff_ed_foe, buff_pd_foe, buff_spd_foe, buff_acc_foe,
        ):
            if value != 0:
                steal_candidates.append(abs(value))
        apply_stats_steal(
            battle_state,
            attacker_player_idx,
            target_player_idx,
            amount=max(steal_candidates) if steal_candidates else 0,
        )
    elif effect_type == EffectType.STATS_CHAOS:
        apply_stats_chaos(battle_state, target_player_idx)
    elif effect_type == EffectType.STATS_PACIFIC:
        apply_stats_pacific(battle_state, target_player_idx)
    elif effect_type == EffectType.ETHEREAL:
        apply_ethereal(battle_state, target_player_idx, ethereal_turns=turns)
    elif effect_type == EffectType.CLEANSER:
        apply_cleanse(battle_state, target_player_idx)
    elif effect_type == EffectType.PURGE:
        apply_purge(battle_state, target_player_idx)
    elif effect_type == EffectType.SURPRISE:
        apply_surprise(battle_state, target_player_idx)
    elif effect_type == EffectType.ATTACK:
        pass
    elif effect_type == EffectType.FORCESWITCH:
        pass
    return True



def clear_status_effects(battle_state: BattleState, player_idx: int) -> None:
    battle_state.status.ethereal[player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.confuse[player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.sleep[player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.confuse_immunity[player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.sleep_immunity[player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.paralyze_immunity[player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.anti_heal_immunity[player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.paralyze[player_idx, ACTIVE_SLOT_INDEX] = 0
    _clear_stacked_effect_for_active(
        battle_state.status.poison_power,
        battle_state.status.poison_duration,
        battle_state.status.poison_source_ability_id,
        battle_state.status.poison_source_miscrit_id,
        player_idx,
    )
    _clear_stacked_effect_for_active(
        battle_state.status.dot_power,
        battle_state.status.dot_duration,
        battle_state.status.dot_source_ability_id,
        battle_state.status.dot_source_miscrit_id,
        player_idx,
    )
    battle_state.status.hot_power[player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.hot_duration[player_idx, ACTIVE_SLOT_INDEX] = 0
    # We don't reset bleed damage on switch, it persists until cured or fainted.
    battle_state.status.bleed_duration[player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.switch_curse_damage[player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.switch_curse_duration[player_idx, ACTIVE_SLOT_INDEX] = 0
    # We don't reset disease damage on switch, it persists until cured or fainted.
    battle_state.status.disease_duration[player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.block_amount[player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.barbed_stacks[player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.bot_power_self[player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.bot_duration[player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.bot_keys_mask[player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.elemental_weakness_removed[player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.buff_ea[player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.buff_pa[player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.buff_ed[player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.buff_pd[player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.buff_spd[player_idx, ACTIVE_SLOT_INDEX] = 0
    battle_state.status.buff_acc[player_idx, ACTIVE_SLOT_INDEX] = 0

class EffectDamages(Enum):
    BARBED_DAMAGE = 10
    BLEED_DAMAGE = 4
    MAX_BLEED_DAMAGE = 20
    SWITCH_CURSE_DAMAGE = 4
    MAX_SWITCH_CURSE_DAMAGE = 16
    DISEASE_DAMAGE = 4
    MAX_DISEASE_DAMAGE = 20

def get_barbed_damage(battle_state: BattleState, defender_idx: int) -> int:
    if battle_state.status.barbed_stacks[defender_idx, ACTIVE_SLOT_INDEX] <= 0:
        return 0
    return EffectDamages.BARBED_DAMAGE.value

def get_bleeding_damage(battle_state: BattleState, defender_idx: int) -> int:
    if battle_state.status.bleed_duration[defender_idx, ACTIVE_SLOT_INDEX] <= 0:
        return 0
    damage = battle_state.status.bleed_damage[defender_idx, ACTIVE_SLOT_INDEX] = min(
        EffectDamages.MAX_BLEED_DAMAGE.value,
        battle_state.status.bleed_damage[defender_idx, ACTIVE_SLOT_INDEX] + EffectDamages.BLEED_DAMAGE.value,
    )
    return damage

def get_switch_curse_damage(battle_state: BattleState, defender_idx: int) -> int:
    if battle_state.status.switch_curse_duration[defender_idx, ACTIVE_SLOT_INDEX] <= 0:
        return 0
    damage = battle_state.status.switch_curse_damage[defender_idx, ACTIVE_SLOT_INDEX] = min(
        EffectDamages.MAX_SWITCH_CURSE_DAMAGE.value,
        battle_state.status.switch_curse_damage[defender_idx, ACTIVE_SLOT_INDEX] + EffectDamages.SWITCH_CURSE_DAMAGE.value,
    )
    return damage

def get_disease_damage(battle_state: BattleState, defender_idx: int) -> int:
    if battle_state.status.disease_duration[defender_idx, ACTIVE_SLOT_INDEX] <= 0:
        return 0
    damage = battle_state.status.disease_damage[defender_idx, ACTIVE_SLOT_INDEX]
    damage = battle_state.status.disease_damage[defender_idx, ACTIVE_SLOT_INDEX] = min(
        EffectDamages.MAX_DISEASE_DAMAGE.value,
        battle_state.status.disease_damage[defender_idx, ACTIVE_SLOT_INDEX] + EffectDamages.DISEASE_DAMAGE.value,
    )

    return damage

def get_poison_damage(battle_state: BattleState, defender_idx: int) -> int:
    return _sum_active_stacked_power(
        battle_state.status.poison_power[defender_idx, ACTIVE_SLOT_INDEX],
        battle_state.status.poison_duration[defender_idx, ACTIVE_SLOT_INDEX],
    )


def get_dot_damage(battle_state: BattleState, defender_idx: int) -> int:
    return _sum_active_stacked_power(
        battle_state.status.dot_power[defender_idx, ACTIVE_SLOT_INDEX],
        battle_state.status.dot_duration[defender_idx, ACTIVE_SLOT_INDEX],
    )

def get_effects_damage_breakdown(
    battle_state: BattleState,
    defender_idx: int,
) -> tuple[int, int, int, int, int, int, int]:
    if battle_state.status.ethereal[defender_idx, ACTIVE_SLOT_INDEX] > 0:
        return (0, 0, 0, 0, 0, 0, 0)

    barbed_damage = get_barbed_damage(battle_state, defender_idx)
    bleed_damage = get_bleeding_damage(battle_state, defender_idx)
    switch_curse_damage = get_switch_curse_damage(battle_state, defender_idx)
    disease_damage = get_disease_damage(battle_state, defender_idx)
    poison_damage = get_poison_damage(battle_state, defender_idx)
    dot_damage = get_dot_damage(battle_state, defender_idx)
    total_damage = (
        barbed_damage
        + bleed_damage
        + switch_curse_damage
        + disease_damage
        + poison_damage
        + dot_damage
    )
    return (
        barbed_damage,
        bleed_damage,
        switch_curse_damage,
        disease_damage,
        poison_damage,
        dot_damage,
        total_damage,
    )


def get_effects_damage(battle_state: BattleState, defender_idx: int) -> int:
    return get_effects_damage_breakdown(battle_state, defender_idx)[6]


def tick_end_of_move_effect_durations(battle_state: BattleState, player_idx: int) -> None:
    slot_idx = ACTIVE_SLOT_INDEX
    st = battle_state.status

    # Crowd-control and immunity durations.
    if st.ethereal[player_idx, slot_idx] > 0:
        st.ethereal[player_idx, slot_idx] -= 1
    if st.confuse[player_idx, slot_idx] > 0:
        st.confuse[player_idx, slot_idx] -= 1
    if st.sleep[player_idx, slot_idx] > 0:
        st.sleep[player_idx, slot_idx] -= 1
    if st.confuse_immunity[player_idx, slot_idx] > 0:
        st.confuse_immunity[player_idx, slot_idx] -= 1
    if st.sleep_immunity[player_idx, slot_idx] > 0:
        st.sleep_immunity[player_idx, slot_idx] -= 1
    if st.paralyze_immunity[player_idx, slot_idx] > 0:
        st.paralyze_immunity[player_idx, slot_idx] -= 1
    if st.anti_heal_immunity[player_idx, slot_idx] > 0:
        st.anti_heal_immunity[player_idx, slot_idx] -= 1
    if st.paralyze[player_idx, slot_idx] > 0:
        st.paralyze[player_idx, slot_idx] -= 1

    # Damage-over-time and timed utility effects.
    poison_duration_row = st.poison_duration[player_idx, slot_idx]
    poison_power_row = st.poison_power[player_idx, slot_idx]
    poison_source_ability_row = st.poison_source_ability_id[player_idx, slot_idx]
    poison_source_miscrit_row = st.poison_source_miscrit_id[player_idx, slot_idx]
    for source_idx in range(poison_duration_row.shape[0]):
        if poison_duration_row[source_idx] <= 0:
            continue
        poison_duration_row[source_idx] -= 1
        if poison_duration_row[source_idx] == 0:
            poison_power_row[source_idx] = 0
            poison_source_ability_row[source_idx] = SOURCE_ID_MISSING
            poison_source_miscrit_row[source_idx] = SOURCE_ID_MISSING

    dot_duration_row = st.dot_duration[player_idx, slot_idx]
    dot_power_row = st.dot_power[player_idx, slot_idx]
    dot_source_ability_row = st.dot_source_ability_id[player_idx, slot_idx]
    dot_source_miscrit_row = st.dot_source_miscrit_id[player_idx, slot_idx]
    for source_idx in range(dot_duration_row.shape[0]):
        if dot_duration_row[source_idx] <= 0:
            continue
        dot_duration_row[source_idx] -= 1
        if dot_duration_row[source_idx] == 0:
            dot_power_row[source_idx] = 0
            dot_source_ability_row[source_idx] = SOURCE_ID_MISSING
            dot_source_miscrit_row[source_idx] = SOURCE_ID_MISSING

    if st.hot_duration[player_idx, slot_idx] > 0:
        st.hot_duration[player_idx, slot_idx] -= 1
        if st.hot_duration[player_idx, slot_idx] == 0:
            st.hot_power[player_idx, slot_idx] = 0

    if st.bleed_duration[player_idx, slot_idx] > 0:
        st.bleed_duration[player_idx, slot_idx] -= 1
        if st.bleed_duration[player_idx, slot_idx] == 0:
            st.bleed_damage[player_idx, slot_idx] = 0

    if st.switch_curse_duration[player_idx, slot_idx] > 0:
        st.switch_curse_duration[player_idx, slot_idx] -= 1
        if st.switch_curse_duration[player_idx, slot_idx] == 0:
            st.switch_curse_damage[player_idx, slot_idx] = 0

    if st.disease_duration[player_idx, slot_idx] > 0:
        st.disease_duration[player_idx, slot_idx] -= 1
        if st.disease_duration[player_idx, slot_idx] == 0:
            st.disease_damage[player_idx, slot_idx] = 0

    if st.bot_duration[player_idx, slot_idx] > 0:
        st.bot_duration[player_idx, slot_idx] -= 1
        if st.bot_duration[player_idx, slot_idx] == 0:
            st.bot_power_self[player_idx, slot_idx] = 0
            st.bot_keys_mask[player_idx, slot_idx] = 0
