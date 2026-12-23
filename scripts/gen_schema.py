#!/usr/bin/env python3
"""Regenerate schema/ir-1.0.json from the pydantic IR models."""

from pathlib import Path

from dcomp.ir.io import write_schema

if __name__ == "__main__":
    out = write_schema(Path(__file__).resolve().parent.parent / "schema" / "ir-1.0.json")
    print(f"wrote {out}")
