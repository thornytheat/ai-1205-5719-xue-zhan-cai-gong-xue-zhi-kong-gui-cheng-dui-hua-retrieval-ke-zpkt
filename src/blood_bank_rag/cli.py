"""Structured CLI entrypoints for blood-bank RAG compliance verification."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from blood_bank_rag.core import BloodBankError, load_json_file
from blood_bank_rag.pipeline import BloodBankRAGPipeline


def _run_demo(db_path: str | None) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="blood_bank_demo_") as tmp_dir:
        target_db = db_path or str(Path(tmp_dir) / "demo.sqlite3")
        pipe = BloodBankRAGPipeline(db_path=target_db)
        try:
            dialog_path = pipe.sample_dir / "coldchain_dialog_queries.json"
            scenarios = load_json_file(dialog_path).get("scenarios", [])
            outputs = []
            for sc in scenarios[:2]:
                res = pipe.ask(
                    role=sc["role"],
                    turns=sc["turns"],
                    query_timestamp=sc["timestamp"],
                )
                outputs.append({
                    "scenario_id": sc["scenario_id"],
                    "title": sc["title"],
                    "detected_component": res["resolved_query"]["detected_component"],
                    "anaphora_resolved": res["resolved_query"]["anaphora_resolved"],
                    "overall_status": res["compliance_report"]["overall_status"],
                    "sentence_verdicts": res["compliance_report"]["sentence_verdicts"],
                })
            audit = pipe.audit_summary()
            return {"mode": "demo", "scenarios": outputs, "audit_summary": audit}
        finally:
            pipe.close()


def _run_degraded(db_path: str | None) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="blood_bank_degraded_") as tmp_dir:
        target_db = db_path or str(Path(tmp_dir) / "degraded.sqlite3")
        pipe = BloodBankRAGPipeline(db_path=target_db)
        try:
            dialog_path = pipe.sample_dir / "coldchain_dialog_queries.json"
            scenarios = load_json_file(dialog_path).get("scenarios", [])
            acl_case = pipe.ask(
                role=scenarios[2]["role"],
                turns=scenarios[2]["turns"],
                query_timestamp=scenarios[2]["timestamp"],
            )
            ood_case = pipe.ask(
                role=scenarios[3]["role"],
                turns=scenarios[3]["turns"],
                query_timestamp=scenarios[3]["timestamp"],
            )
            # Trigger optimistic version conflict after valid revocation
            receipt = pipe.revoke_sop(
                doc_id="SOP-RBC-CC-01-V2",
                expected_row_version=1,
                superseded_by="SOP-RBC-CC-01-V3",
                new_status="SUPERSEDED",
            )
            stale_error: dict[str, Any] = {}
            try:
                pipe.revoke_sop(
                    doc_id="SOP-RBC-CC-01-V2",
                    expected_row_version=1,
                    superseded_by="SOP-RBC-CC-01-V4",
                    new_status="REVOKED",
                )
            except BloodBankError as err:
                stale_error = err.to_dict()

            return {
                "mode": "degraded",
                "acl_blocked_case": {
                    "scenario_id": scenarios[2]["scenario_id"],
                    "status": acl_case["compliance_report"]["overall_status"],
                    "denied_docs": acl_case["acl_pruning"]["denied_doc_ids"],
                },
                "ood_rejected_case": {
                    "scenario_id": scenarios[3]["scenario_id"],
                    "status": ood_case["compliance_report"]["overall_status"],
                    "ood_reason": ood_case["compliance_report"]["ood_reason"],
                    "free_energy": ood_case["compliance_report"]["free_energy_score"],
                },
                "revocation_propagation": receipt.to_dict(),
                "stale_optimistic_lock_error": stale_error,
                "audit_summary": pipe.audit_summary(),
            }
        finally:
            pipe.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="blood-bank-rag",
        description="Blood-bank cold-chain & QC conversational RAG compliance CLI.",
    )
    parser.add_argument("--db-path", default=None, help="Optional SQLite WAL path.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run normal multi-turn blood-bank QC compliance demo.")
    sub.add_parser("degraded", help="Run ACL violation, OOD noise, and optimistic-lock conflict demo.")

    ask_p = sub.add_parser("ask", help="Evaluate a QC inquiry for a station role.")
    ask_p.add_argument("--role", required=True, help="CollectionNurse | LabQC | ColdChainOps | TransfusionDirector")
    ask_p.add_argument("--query", required=True, action="append", help="Dialog turn text (repeatable).")
    ask_p.add_argument("--timestamp", default="2026-10-12T09:30:00Z")

    rev_p = sub.add_parser("revoke", help="Revoke or supersede an SOP with optimistic version check.")
    rev_p.add_argument("--doc-id", required=True)
    rev_p.add_argument("--expected-version", required=True, type=int)
    rev_p.add_argument("--superseded-by", default=None)
    rev_p.add_argument("--status", default="REVOKED")

    sub.add_parser("inspect", help="Inspect current WAL SOPs, ACLs, epoch hash, and audit summary.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            result = _run_demo(args.db_path)
        elif args.command == "degraded":
            result = _run_degraded(args.db_path)
        elif args.command == "ask":
            pipe = BloodBankRAGPipeline(db_path=args.db_path)
            try:
                turns = [{"turn_id": idx, "text": txt} for idx, txt in enumerate(args.query, start=1)]
                result = pipe.ask(role=args.role, turns=turns, query_timestamp=args.timestamp)
            finally:
                pipe.close()
        elif args.command == "revoke":
            pipe = BloodBankRAGPipeline(db_path=args.db_path)
            try:
                result = pipe.revoke_sop(
                    doc_id=args.doc_id,
                    expected_row_version=args.expected_version,
                    superseded_by=args.superseded_by,
                    new_status=args.status,
                ).to_dict()
            finally:
                pipe.close()
        elif args.command == "inspect":
            pipe = BloodBankRAGPipeline(db_path=args.db_path)
            try:
                result = {
                    "epoch": pipe.registry_service.current_epoch().to_dict(),
                    "documents": [d.to_dict() for d in pipe.registry_service.list_documents()],
                    "acl_rules": [r.to_dict() for r in pipe.registry_service.list_acl_rules()],
                    "audit": pipe.audit_summary(),
                }
            finally:
                pipe.close()
        else:
            parser.error(f"Unknown command: {args.command}")
            return 2
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except BloodBankError as exc:
        print(json.dumps(exc.to_dict(), ensure_ascii=False, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
