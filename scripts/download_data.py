#!/usr/bin/env python
from __future__ import annotations

from pathlib import Path

from datasets import load_dataset


def main() -> None:
    out = Path("data/raw/openadmet_expansionrx")
    out.parent.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("openadmet/openadmet-expansionrx-challenge-data")
    ds.save_to_disk(str(out))
    print(f"Saved dataset to {out}")


if __name__ == "__main__":
    main()

