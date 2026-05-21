"""D20.G.4 — D18 flag-flip gate.

`DEVELOPER_DEBT.md` D20.G.4; `D18` acceptance + `D20_PROTOCOL.md` §0
rule 2. The D18 derived-signal scaffold ships *off by default* and the
*value claim* is **D6-gated** (audit standing rule). Flipping
``features.derived_signals_enabled: true`` while D6 is still ahead
introduces feature breadth on insufficient data — overfit-toxic per the
audit rule. This module is the CI gate that makes that flip impossible
to do silently.

Acceptance for a "true" flip:
  1. ``D20_PROTOCOL.md`` §7 Amendments has a non-empty entry, **OR**
  2. The latest git commit message contains the explicit tag
     ``[D6-GATED-OVERRIDE]``.

Either signals that the operator consciously crossed the D6 wall.
Without one of them the gate raises :class:`D18FlagFlipError` and the
G.4 CI test fails with an operator-friendly message.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Callable, List, Optional

import yaml

D6_OVERRIDE_TAG = "[D6-GATED-OVERRIDE]"
D18_FLAG_KEY = "derived_signals_enabled"
PROTOCOL_PATH_REL = Path("docs") / "D20_PROTOCOL.md"
CONFIG_PATH_REL = Path("config") / "config.yaml"


class D18FlagFlipError(RuntimeError):
    """Raised when ``features.derived_signals_enabled: true`` is in
    effect without either a §7 amendment or a ``[D6-GATED-OVERRIDE]``
    commit tag. The error message is operator-friendly."""


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


# --- amendment-section parser ----------------------------------------


def _amendment_section_has_entries(protocol_text: str) -> bool:
    """True iff §7 Amendments has at least one **real** entry.

    The locked protocol ships §7 with a single placeholder bullet
    ``"*(none yet — protocol locked YYYY-MM-DD)*"``; we treat anything
    OTHER than that placeholder as a real amendment.
    """
    m = re.search(r"^##\s*7\.\s*Amendments\b", protocol_text,
                  flags=re.MULTILINE)
    if not m:
        return False
    section = protocol_text[m.end():]
    # Real amendment bullets start with "- " and are NOT the placeholder
    for line in section.splitlines():
        s = line.strip()
        if not s.startswith("- "):
            continue
        # Strip the bullet
        body = s[2:].strip()
        if body.startswith("*(none yet"):
            continue
        # Any other "- ..." bullet counts as an amendment entry
        return True
    return False


# --- commit-message provider ----------------------------------------


def default_commit_message_provider() -> str:
    """Return ``HEAD``'s commit message (``git log -1 --format=%B``).
    Returns ``""`` when git is unavailable or the call fails — callers
    are expected to also check the amendment path."""
    try:
        out = subprocess.check_output(
            ["git", "log", "-1", "--format=%B"],
            cwd=str(_repo_root()),
            stderr=subprocess.DEVNULL, timeout=10,
        )
        return out.decode("utf-8", errors="replace")
    except (subprocess.CalledProcessError, FileNotFoundError,
            subprocess.TimeoutExpired):
        return ""


def commit_has_override_tag(
    provider: Callable[[], str] = default_commit_message_provider,
) -> bool:
    """True iff the HEAD commit message contains :data:`D6_OVERRIDE_TAG`."""
    msg = provider() or ""
    return D6_OVERRIDE_TAG in msg


# --- config reader ---------------------------------------------------


def read_d18_flag(config_path: Path) -> bool:
    """Return the value of ``features.derived_signals_enabled`` in the
    given YAML config. Missing key ⇒ False (today's safe default)."""
    try:
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise FileNotFoundError(
            f"D20.G.4: cannot read config {config_path!s}: {exc}") from exc
    if not isinstance(cfg, dict):
        return False
    features = cfg.get("features", {}) or {}
    return bool(features.get(D18_FLAG_KEY, False))


# --- main entry ------------------------------------------------------


def verify_d18_flag_gate(
    config_path: Optional[Path] = None,
    protocol_path: Optional[Path] = None,
    *,
    commit_message_provider: Callable[[], str] = default_commit_message_provider,
) -> List[str]:
    """Return drift findings; empty list = the flag is either OFF or
    explicitly authorised. Each non-empty finding is a single
    actionable message for the operator.

    Parameters
    ----------
    config_path
        Override the default ``config/config.yaml`` location.
    protocol_path
        Override the default ``docs/D20_PROTOCOL.md`` location.
    commit_message_provider
        Callable returning the relevant commit message. Defaults to
        the HEAD commit via git; tests inject a stub.
    """
    if config_path is None:
        config_path = _repo_root() / CONFIG_PATH_REL
    if protocol_path is None:
        protocol_path = _repo_root() / PROTOCOL_PATH_REL

    findings: List[str] = []
    try:
        flag_on = read_d18_flag(config_path)
    except FileNotFoundError as exc:
        return [str(exc)]

    if not flag_on:
        return []                              # default state: pass

    # Flag is ON → require explicit authorisation.
    amend_ok = False
    if protocol_path.exists():
        amend_ok = _amendment_section_has_entries(
            protocol_path.read_text(encoding="utf-8"))
    tag_ok = commit_has_override_tag(commit_message_provider)
    if amend_ok or tag_ok:
        return []                              # authorised

    findings.append(
        f"D20.G.4: features.{D18_FLAG_KEY} is TRUE but neither "
        f"`D20_PROTOCOL.md` §7 Amendments has an entry nor does the "
        f"latest commit message carry `{D6_OVERRIDE_TAG}`. Flipping "
        f"the D18 derived-signal scaffold on while D6 is still ahead "
        f"adds feature breadth on insufficient data (audit standing "
        f"rule). Either: (a) revert "
        f"features.{D18_FLAG_KEY} to false, or (b) document the "
        f"override in §7 of `docs/D20_PROTOCOL.md`, or (c) include "
        f"`{D6_OVERRIDE_TAG}` in the commit message of the change."
    )
    return findings


def assert_d18_flag_gate(*args, **kwargs) -> None:
    """Convenience wrapper: raise :class:`D18FlagFlipError` when the
    gate finds any drift. Use in entry points (e.g. trainer init) that
    must refuse rather than just warn."""
    findings = verify_d18_flag_gate(*args, **kwargs)
    if findings:
        raise D18FlagFlipError("\n".join(findings))
