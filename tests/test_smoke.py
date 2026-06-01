import unittest

from miscrits_lookup_tables import AbilityType, ability_type_for_id
from miscrits_objects import get_random_miscrit_packs, load_default_repository
from miscrits_simulations import (
    AMOUNT_OF_MISCRITS,
    PACK_POINTS,
    initialize_battle_state_from_packs,
    initialize_simulation_tables,
)


class SmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo = load_default_repository(".")
        cls.tables = initialize_simulation_tables(include_debug_strings=False)

    def test_repository_loads_expected_data(self):
        self.assertGreaterEqual(len(self.repo.by_id), 300)
        self.assertGreater(len(self.tables.abilities.exists), 1000)
        self.assertGreater(len(self.tables.effects.creature_id), 1000)

    def test_can_initialize_random_battle_state(self):
        packs = get_random_miscrit_packs(
            repo=self.repo,
            num_packs=2,
            pack_size=AMOUNT_OF_MISCRITS,
            pack_points=PACK_POINTS,
            seed=7,
        )
        battle_state = initialize_battle_state_from_packs(self.tables, packs)

        self.assertEqual(battle_state.miscrit_ids.shape, (2, AMOUNT_OF_MISCRITS))
        self.assertEqual(battle_state.ability_ids.shape, (2, AMOUNT_OF_MISCRITS, 12))
        self.assertTrue((battle_state.current_hp > 0).any())

    def test_basic_ability_lookup_classification(self):
        burn_id = 1
        self.assertEqual(
            ability_type_for_id(self.tables.abilities, burn_id),
            AbilityType.ATTACK,
        )


if __name__ == "__main__":
    unittest.main()
