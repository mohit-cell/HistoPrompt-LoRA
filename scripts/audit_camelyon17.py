#!/usr/bin/env python3
"""Print a Camelyon17-WILDS metadata/path audit as JSON."""

from __future__ import annotations

import argparse

from histoprompt_lora.data import audit_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_root")
    args = parser.parse_args()
    print(audit_dataset(args.dataset_root).to_json())


if __name__ == "__main__":
    main()
