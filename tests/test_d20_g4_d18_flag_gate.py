"""D20.G.4 — D18 flag-flip gate (deterministic).

`DEVELOPER_DEBT.md` D20.G.4; `D18` acceptance + `D20_PROTOCOL.md` §0
rule 2. Verifies:
  * default config (flag OFF) → no findings;
  * flag ON without authorisation → operator-friendly finding;
  * §7 amendment entry authorises the flip;
  * `[D6-GATED-OVERRIDE]` tag in HEAD commit authorises;
  * the live current repo state is clean (this serves as a real CI
    gate, not a unit test only).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from dashbox_ml.diagnostics.d18_flag_gate import (
    D6_OVERRIDE_TAG,
    D18_FLAG_KEY,
    D18FlagFlipError,
    _amendment_section_has_entries,
    assert_d18_flag_gate,
    read_d18_flag,
    verify_d18_flag_gate,
)

REPO = Path(__file__).resolve().parent.parent


# --- amendment-section parser ----------------------------------------

def test_amendment_section_with_placeholder_is_empty():
    text = (
        "# title\n\n"
        "## 7. Amendments\n\n"
        "*Append-only log.*\n\n"
        "- *(none yet — protocol locked 2026-05-21)*\n"
    )
    assert _amendment_section_has_entries(text) is False


def test_amendment_section_with_real_entry_is_non_empty():
    text = (
        "## 7. Amendments\n\n"
        "- *(none yet — protocol locked 2026-05-21)*\n"
        "- 2026-06-20, melati-network: amend §2 to add E7 metric — "
        "ratified after auditor approval.\n"
    )
    assert _amendment_section_has_entries(text) is True


def test_amendment_section_missing_returns_false():
    text = "## 1. Intro\n\nNo §7 here.\n"
    assert _amendment_section_has_entries(text) is False


# --- read_d18_flag ---------------------------------------------------

def test_read_flag_default_false(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("features:\n  other_key: 1\n", encoding="utf-8")
    assert read_d18_flag(p) is False


def test_read_flag_explicit_true(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text(
        f"features:\n  {D18_FLAG_KEY}: true\n", encoding="utf-8")
    assert read_d18_flag(p) is True


def test_read_flag_explicit_false(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text(
        f"features:\n  {D18_FLAG_KEY}: false\n", encoding="utf-8")
    assert read_d18_flag(p) is False


def test_read_flag_missing_features_section(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("inference:\n  foo: 1\n", encoding="utf-8")
    assert read_d18_flag(p) is False


def test_read_flag_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_d18_flag(tmp_path / "no_such.yaml")


# --- verify_d18_flag_gate flow --------------------------------------

def _mk_config_with_flag(tmp_path, *, flag: bool) -> Path:
    p = tmp_path / "config.yaml"
    p.write_text(
        f"features:\n  {D18_FLAG_KEY}: {'true' if flag else 'false'}\n",
        encoding="utf-8")
    return p


def _mk_protocol(tmp_path, *, amended: bool) -> Path:
    p = tmp_path / "D20_PROTOCOL.md"
    base = ("## 7. Amendments\n\n"
            "*Append-only log.*\n\n"
            "- *(none yet — protocol locked 2026-05-21)*\n")
    if amended:
        base += ("- 2026-06-20, ops: §2 amendment ratified.\n")
    p.write_text(base, encoding="utf-8")
    return p


def test_flag_off_returns_no_findings(tmp_path):
    cfg = _mk_config_with_flag(tmp_path, flag=False)
    proto = _mk_protocol(tmp_path, amended=False)
    findings = verify_d18_flag_gate(
        config_path=cfg, protocol_path=proto,
        commit_message_provider=lambda: "just a normal commit",
    )
    assert findings == []


def test_flag_on_without_authorisation_flags(tmp_path):
    cfg = _mk_config_with_flag(tmp_path, flag=True)
    proto = _mk_protocol(tmp_path, amended=False)
    findings = verify_d18_flag_gate(
        config_path=cfg, protocol_path=proto,
        commit_message_provider=lambda: "boring commit msg",
    )
    assert len(findings) == 1
    msg = findings[0]
    assert "D20.G.4" in msg
    assert D18_FLAG_KEY in msg
    assert "TRUE" in msg
    assert D6_OVERRIDE_TAG in msg
    assert "§7" in msg


def test_flag_on_with_amendment_passes(tmp_path):
    cfg = _mk_config_with_flag(tmp_path, flag=True)
    proto = _mk_protocol(tmp_path, amended=True)
    findings = verify_d18_flag_gate(
        config_path=cfg, protocol_path=proto,
        commit_message_provider=lambda: "boring commit msg",
    )
    assert findings == []


def test_flag_on_with_commit_tag_passes(tmp_path):
    cfg = _mk_config_with_flag(tmp_path, flag=True)
    proto = _mk_protocol(tmp_path, amended=False)
    findings = verify_d18_flag_gate(
        config_path=cfg, protocol_path=proto,
        commit_message_provider=lambda: (
            "feat: enable D18 derived signals\n\n"
            f"{D6_OVERRIDE_TAG}: validated by auditor 2026-08-05."),
    )
    assert findings == []


def test_flag_on_with_both_signals_still_passes(tmp_path):
    """Belt-and-braces: amendment AND tag both present."""
    cfg = _mk_config_with_flag(tmp_path, flag=True)
    proto = _mk_protocol(tmp_path, amended=True)
    findings = verify_d18_flag_gate(
        config_path=cfg, protocol_path=proto,
        commit_message_provider=lambda: f"x {D6_OVERRIDE_TAG} y",
    )
    assert findings == []


def test_missing_config_returns_finding(tmp_path):
    findings = verify_d18_flag_gate(
        config_path=tmp_path / "no_file.yaml",
        protocol_path=tmp_path / "no_proto.md",
        commit_message_provider=lambda: "")
    assert len(findings) == 1
    assert "cannot read config" in findings[0]


# --- assert_d18_flag_gate ---------------------------------------------

def test_assert_passes_when_clean(tmp_path):
    cfg = _mk_config_with_flag(tmp_path, flag=False)
    proto = _mk_protocol(tmp_path, amended=False)
    assert_d18_flag_gate(
        config_path=cfg, protocol_path=proto,
        commit_message_provider=lambda: "msg")        # no raise


def test_assert_raises_when_drift(tmp_path):
    cfg = _mk_config_with_flag(tmp_path, flag=True)
    proto = _mk_protocol(tmp_path, amended=False)
    with pytest.raises(D18FlagFlipError) as exc:
        assert_d18_flag_gate(
            config_path=cfg, protocol_path=proto,
            commit_message_provider=lambda: "msg")
    assert D6_OVERRIDE_TAG in str(exc.value)
    assert "§7" in str(exc.value)


# --- live current-repo gate (real CI guard) ---------------------------

def test_current_repo_d18_flag_gate_clean():
    """The live current repo state must pass — this serves as the
    actual CI gate. If this fails, follow the message in the
    finding."""
    findings = verify_d18_flag_gate()
    assert findings == [], "\n".join(findings)
