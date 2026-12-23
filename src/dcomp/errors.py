"""Failure types shared across stages."""

from __future__ import annotations


class StageError(Exception):
    """A recoverable failure inside one pipeline stage.

    The pipeline records the error, drops the offending region, and continues.
    """

    def __init__(
        self,
        stage: str,
        message: str,
        *,
        region_id: str | None = None,
        cause: BaseException | None = None,
    ) -> None:
        self.stage = stage
        self.message = message
        self.region_id = region_id
        self.cause = cause
        super().__init__(self._format())

    def _format(self) -> str:
        where = f"{self.stage}"
        if self.region_id is not None:
            where += f"[{self.region_id}]"
        suffix = f" ({type(self.cause).__name__}: {self.cause})" if self.cause else ""
        return f"{where}: {self.message}{suffix}"
