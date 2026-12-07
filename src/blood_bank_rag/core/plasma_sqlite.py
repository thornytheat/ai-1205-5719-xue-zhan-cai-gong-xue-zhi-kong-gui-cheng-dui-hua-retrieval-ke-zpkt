"""SQLite WAL connection manager, atomic JSON I/O, and /work:ro writable fallback."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
from enum import Enum
from pathlib import Path
from typing import Any


class ReasonCode(str, Enum):
    OK = "OK"
    ACL_DENIED = "ACL_DENIED"
    ACL_EMPTY_SCOPE = "ACL_EMPTY_SCOPE"
    SOP_SUPERSEDED = "SOP_SUPERSEDED"
    SOP_REVOKED = "SOP_REVOKED"
    SOP_NOT_EFFECTIVE = "SOP_NOT_EFFECTIVE"
    SOP_OVERLAP_CONFLICT = "SOP_OVERLAP_CONFLICT"
    STALE_VERSION_CONFLICT = "STALE_VERSION_CONFLICT"
    STALE_POLICY_CACHE = "STALE_POLICY_CACHE"
    OOD_OUT_OF_SCOPE = "OOD_OUT_OF_SCOPE"
    UNGROUNDED_CLAIM = "UNGROUNDED_CLAIM"
    EMPTY_QUERY = "EMPTY_QUERY"
    INVALID_ARGUMENT = "INVALID_ARGUMENT"
    CALIBRATION_BATCH_NOT_FOUND = "CALIBRATION_BATCH_NOT_FOUND"
    CALIBRATION_BATCH_UNUSABLE = "CALIBRATION_BATCH_UNUSABLE"
    CALIBRATION_RELEASE_CONFLICT = "CALIBRATION_RELEASE_CONFLICT"
    CALIBRATION_SWITCH_FAILED = "CALIBRATION_SWITCH_FAILED"
    CALIBRATION_RETRY_NOT_RECOVERABLE = "CALIBRATION_RETRY_NOT_RECOVERABLE"


class BloodBankError(Exception):
    """Structured domain exception carrying a deterministic reason code."""

    def __init__(
        self,
        code: ReasonCode,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_code": self.code.value,
            "message": self.message,
            "details": self.details,
        }


def canonical_sha256(payload: Any) -> str:
    """Compute a deterministic SHA-256 hex digest for JSON-serializable payloads."""
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _dir_is_writable(directory: Path) -> bool:
    try:
        directory.mkdir(parents=True, exist_ok=True)
        probe = directory / f".probe_{os.getpid()}"
        with probe.open("w", encoding="utf-8") as handle:
            handle.write("ok")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def resolve_writable_path(target_path: str | Path, namespace: str = "blood_bank_rag") -> Path:
    """Resolve a writable path, falling back to temp storage when mounted /work:ro."""
    candidate = Path(target_path)
    if _dir_is_writable(candidate.parent):
        if not candidate.exists() or os.access(candidate, os.W_OK):
            return candidate

    digest = hashlib.sha256(str(candidate.resolve()).encode("utf-8")).hexdigest()[:12]
    fallback_dir = Path(tempfile.gettempdir()) / f"{namespace}_{digest}"
    fallback_dir.mkdir(parents=True, exist_ok=True)
    fallback_path = fallback_dir / candidate.name

    if candidate.is_file() and not fallback_path.exists():
        try:
            shutil.copy2(candidate, fallback_path)
        except OSError:
            pass
    return fallback_path


def open_wal_connection(db_path: str | Path) -> tuple[sqlite3.Connection, Path]:
    """Open a SQLite connection configured with WAL mode and writable fallback."""
    resolved = resolve_writable_path(db_path)
    try:
        conn = sqlite3.connect(str(resolved), timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn, resolved
    except sqlite3.OperationalError:
        fallback_dir = Path(tempfile.gettempdir()) / f"blood_bank_rag_wal_{os.getpid()}"
        fallback_dir.mkdir(parents=True, exist_ok=True)
        fallback = fallback_dir / Path(db_path).name
        conn = sqlite3.connect(str(fallback), timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn, fallback


def atomic_write_json(path: str | Path, data: Any) -> Path:
    """Atomically write JSON via temp file + fsync + os.replace with ro fallback."""
    resolved = resolve_writable_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{resolved.name}.",
        suffix=".tmp",
        dir=str(resolved.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, resolved)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return resolved


def load_json_file(path: str | Path) -> Any:
    """Read UTF-8 JSON (stripping optional UTF-8 BOM)."""
    raw = Path(path).read_text(encoding="utf-8-sig")
    return json.loads(raw)


def default_project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def load_policy_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load blood_bank_policy.json or return deterministic fallback defaults."""
    fallback = {
        "code_version": "blood_bank_rag-0.1.0",
        "roles": ["CollectionNurse", "LabQC", "ColdChainOps", "TransfusionDirector"],
        "coldchain_thresholds": {
            "RBC": {"min_c": 2.0, "max_c": 6.0, "max_excursion_minutes": 30},
            "FFP": {"min_c": -60.0, "max_c": -18.0, "max_thaw_hours_4c": 24},
            "Platelets": {"min_c": 20.0, "max_c": 24.0, "continuous_agitation": True, "max_shelf_days": 5},
        },
        "retrieval": {
            "bm25_k1": 1.5,
            "bm25_b": 0.75,
            "rrf_k": 60,
            "ips_decay_alpha": 0.35,
            "zscore_weight_bm25": 0.55,
            "zscore_weight_dense": 0.45,
            "top_k": 6,
            "softmax_temperature": 0.65,
        },
        "grounding": {
            "calibration_temperature": 1.35,
            "min_ground_score": 0.42,
            "ood_energy_threshold": -1.15,
            "ood_max_sim_threshold": 0.22,
            "min_clause_token_overlap": 0.18,
        },
        "calibration_release": {
            "min_component_labels": 20,
            "improvement_tolerance": 0.0,
            "require_new_not_worse": True,
            "calibration_temperature": 1.35,
            "seed_file": "calibration_batches.json",
            "archive_enabled": True,
        },
    }
    candidate = Path(config_path) if config_path else default_project_root() / "configs" / "blood_bank_policy.json"
    if candidate.is_file():
        loaded = load_json_file(candidate)
        if isinstance(loaded, dict):
            fallback.update(loaded)
    return fallback
