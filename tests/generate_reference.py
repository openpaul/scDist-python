"""Regenerate the committed R reference outputs in ``tests/data``.

    uv run python tests/generate_reference.py            # all scenarios
    uv run python tests/generate_reference.py re_basic   # a subset

Requires pixi (the R environment is defined in ``r-reference/pixi.toml``).
Datasets are simulated once and stored, so regenerating the references does
not depend on numpy's RNG stream staying stable across versions.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from r_bridge import DATA_DIR, SCENARIOS, run_r, save_dataset  # noqa: E402


def main(names: list[str]) -> None:
    names = names or list(SCENARIOS)
    for ds in sorted({SCENARIOS[n].dataset for n in names}):
        if not (DATA_DIR / f"dataset_{ds}.npz").exists():
            save_dataset(ds)
            print(f"simulated dataset {ds}")
    with tempfile.TemporaryDirectory() as tmp:
        for name in names:
            ref = run_r(SCENARIOS[name], Path(tmp))
            (DATA_DIR / f"{name}.json").write_text(json.dumps(ref))
            print(f"{name}: clusters {ref['vals_names']}  warnings {ref['warnings']}")


if __name__ == "__main__":
    main(sys.argv[1:])
