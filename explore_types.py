from __future__ import annotations

from pathlib import Path

import pandas as pd


def _normalize_type_series(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .str.strip()
        .fillna("")
        .replace("<NA>", "")
        .replace("nan", "")
    )


def export_unique_types(
    attacks_csv: str = "miscrits_attacks.csv",
    effects_csv: str = "miscrits_effects.csv",
    out_dir: str = ".",
) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    attacks = pd.read_csv(attacks_csv)
    effects = pd.read_csv(effects_csv)

    attack_types = _normalize_type_series(attacks["type"])
    effect_types = _normalize_type_series(effects["effect_type"])

    attack_counts = (
        attack_types[attack_types != ""]
        .value_counts(dropna=False)
        .rename_axis("type")
        .reset_index(name="count")
        .sort_values(["count", "type"], ascending=[False, True], ignore_index=True)
    )
    attack_counts.to_csv(out / "unique_attack_types.csv", index=False)

    effect_counts = (
        effect_types[effect_types != ""]
        .value_counts(dropna=False)
        .rename_axis("effect_type")
        .reset_index(name="count")
        .sort_values(["count", "effect_type"], ascending=[False, True], ignore_index=True)
    )
    effect_counts.to_csv(out / "unique_effect_types.csv", index=False)

    combined = pd.concat(
        [
            attack_counts.rename(columns={"type": "value"}).assign(source="attack_type"),
            effect_counts.rename(columns={"effect_type": "value"}).assign(source="effect_type"),
        ],
        ignore_index=True,
    )[["source", "value", "count"]]
    combined.to_csv(out / "unique_types_combined.csv", index=False)

    print(f"Wrote: {out / 'unique_attack_types.csv'}")
    print(f"Wrote: {out / 'unique_effect_types.csv'}")
    print(f"Wrote: {out / 'unique_types_combined.csv'}")
    print(f"Unique attack types: {len(attack_counts)}")
    print(f"Unique effect types: {len(effect_counts)}")


if __name__ == "__main__":
    export_unique_types()
