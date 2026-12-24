from __future__ import annotations

import os

from dcomp.env import load_dotenv


def test_load_dotenv_parses_quotes_comments_exports_and_keeps_existing(
    tmp_path, monkeypatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\n"
        "\n"
        "DCOMP_TEST_PLAIN=abc123\n"
        "export DCOMP_TEST_EXPORTED=hello\n"
        'DCOMP_TEST_QUOTED="two words"\n'
        "DCOMP_TEST_EXISTING=from-file\n"
        "not a key value line\n",
        encoding="utf-8",
    )
    for key in ("DCOMP_TEST_PLAIN", "DCOMP_TEST_EXPORTED", "DCOMP_TEST_QUOTED"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("DCOMP_TEST_EXISTING", "from-env")
    try:
        applied = load_dotenv(env_file)
        assert applied["DCOMP_TEST_PLAIN"] == "abc123"
        assert applied["DCOMP_TEST_EXPORTED"] == "hello"
        assert applied["DCOMP_TEST_QUOTED"] == "two words"
        assert "DCOMP_TEST_EXISTING" not in applied
        assert os.environ["DCOMP_TEST_EXISTING"] == "from-env"
    finally:
        for key in ("DCOMP_TEST_PLAIN", "DCOMP_TEST_EXPORTED", "DCOMP_TEST_QUOTED"):
            os.environ.pop(key, None)


def test_load_dotenv_missing_file_is_noop(tmp_path) -> None:
    assert load_dotenv(tmp_path / "missing.env") == {}
