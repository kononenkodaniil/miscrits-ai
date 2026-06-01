# Miscrits AI Battle Simulator

Miscrits AI Battle Simulator is a Python project that reconstructs Miscrits creature, ability, effect, and stat data into compact lookup tables, then uses those tables to run turn-based battle simulations. The project combines data parsing, rule modeling, numeric simulation, and a baseline decision model for automated battles.

This repository is presented as a portfolio/CV project: it shows practical data engineering, battle-system modeling, and simulation logic around a legacy game dataset.

## Highlights

- Parses and normalizes Miscrits creature, attack, effect, type, and stat data.
- Builds NumPy-backed lookup tables for fast ability, effect, element, and stat access.
- Models battle state with dataclasses and dense arrays for team slots, cooldowns, active effects, buffs, damage over time, healing over time, immunities, and switching.
- Implements many battle mechanics, including elemental relations, poison, bleed, disease, DOT/HOT, shields, buffs, cleanse, purge, stat stealing, forced switching, cooldowns, and faint replacement.
- Includes a baseline move selector that chooses legal actions from the current battle state.
- Provides supporting utilities for scraping/repairing source data, exploring ability/effect types, and logging observed damage samples.

## Repository Map

| Path | Purpose |
| --- | --- |
| `miscrits_simulations.py` | Main battle simulation loop and battle-state transitions. |
| `miscrits_objects.py` | Domain dataclasses and CSV repository loading. |
| `miscrits_lookup_tables.py` | Dense NumPy lookup-table builders for creatures, abilities, and effects. |
| `miscrits_abilities.py` | Ability execution and damage calculation. |
| `miscrits_Effects_Logic.py` | Status effect and secondary effect implementations. |
| `miscrits_baseline.py` | Baseline action-selection policy. |
| `miscrits-parser.py` | Playwright/BeautifulSoup parser for source pages. |
| `repair_miscrits_output.py` | Cleanup and fallback repair helpers for scraped data. |
| `damage_logger.py` | CLI for recording observed battle damage samples. |
| `explore_types.py` | Utility that summarizes unique attack/effect types. |
| `*.csv`, `*.json`, `*.jsonl` | Parsed and calibration datasets used by the simulator. |

## Setup

Use Python 3.12 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you plan to run the scraper/parser, install Playwright browser binaries as well:

```bash
python -m playwright install
```

## Quick Start

Run an interactive simulation:

```bash
python miscrits_simulations.py
```

Load the repository and lookup tables from Python:

```python
from miscrits_objects import load_default_repository
from miscrits_simulations import initialize_simulation_tables

repo = load_default_repository(".")
tables = initialize_simulation_tables(include_debug_strings=False)

print(len(repo.by_id), "miscrits loaded")
print(len(tables.abilities.exists), "ability lookup slots")
```

Summarize ability/effect type coverage:

```bash
python explore_types.py
```

Record an observed damage sample:

```bash
python damage_logger.py \
  --attacker Flue \
  --defender Prawnja \
  --attack Burn \
  --damage 12 \
  --attacker-first \
  --notes "manual calibration sample"
```

## Verification

Basic syntax check:

```bash
python3 -m compileall -q *.py
```

Run smoke tests:

```bash
python3 -m unittest discover -s tests
```

Smoke test for table loading:

```bash
python3 - <<'PY'
from miscrits_objects import load_default_repository
from miscrits_simulations import initialize_simulation_tables

repo = load_default_repository(".")
tables = initialize_simulation_tables(include_debug_strings=False)
print(f"miscrits={len(repo.by_id)} abilities={len(tables.abilities.exists)} effects={len(tables.effects.creature_id)}")
PY
```

## Notes

This is an educational reverse-engineering and simulation project. Miscrits names, descriptions, and source game data belong to their respective owners. The MIT license in this repository applies only to the original project code.
# miscrits-ai
