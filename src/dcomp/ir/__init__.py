"""The IR is the only contract shared across stages."""

from dcomp.ir.io import dumps_document, generate_schema, load_document, save_document, write_schema
from dcomp.ir.model import Document

__all__ = [
    "Document",
    "dumps_document",
    "generate_schema",
    "load_document",
    "save_document",
    "write_schema",
]
