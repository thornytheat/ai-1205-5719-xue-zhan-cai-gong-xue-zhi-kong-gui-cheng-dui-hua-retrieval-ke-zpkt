"""Pure-stdlib ThreadingHTTPServer and zero-port-conflict route dispatcher."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from blood_bank_rag.core import BloodBankError, ReasonCode
from blood_bank_rag.pipeline import BloodBankRAGPipeline

ROUTE_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "module": "core"},
    {"method": "GET", "path": "/routes", "module": "core"},
    {"method": "POST", "path": "/api/v1/blood/query/resolve", "module": "coldchain_query_core"},
    {"method": "POST", "path": "/api/v1/blood/acl/evaluate", "module": "station_role_acl"},
    {"method": "POST", "path": "/api/v1/blood/sop/check-revision", "module": "sop_revision_gate"},
    {"method": "POST", "path": "/api/v1/blood/retrieve/search", "module": "blood_bm25_dense"},
    {"method": "POST", "path": "/api/v1/blood/ground/verify", "module": "clause_ground_checker"},
    {"method": "POST", "path": "/api/v1/blood/registry/mutate", "module": "plasma_doc_registry"},
    {"method": "GET", "path": "/api/v1/blood/audit/trail", "module": "blood_rag_audit"},
    {"method": "POST", "path": "/api/v1/blood/pipeline/ask", "module": "pipeline"},
    {"method": "GET", "path": "/api/v1/blood/calibration/summary", "module": "calibration_batch_release"},
    {"method": "GET", "path": "/api/v1/blood/calibration/batches", "module": "calibration_batch_release"},
    {"method": "GET", "path": "/api/v1/blood/calibration/labels", "module": "calibration_batch_release"},
    {"method": "GET", "path": "/api/v1/blood/calibration/releases", "module": "calibration_batch_release"},
    {"method": "GET", "path": "/api/v1/blood/calibration/scope", "module": "calibration_batch_release"},
    {"method": "GET", "path": "/api/v1/blood/calibration/archive", "module": "calibration_batch_release"},
    {"method": "POST", "path": "/api/v1/blood/calibration/batches/register", "module": "calibration_batch_release"},
    {"method": "POST", "path": "/api/v1/blood/calibration/release", "module": "calibration_batch_release"},
    {"method": "POST", "path": "/api/v1/blood/calibration/retry", "module": "calibration_batch_release"},
    {"method": "POST", "path": "/api/v1/blood/calibration/labels/withdraw", "module": "calibration_batch_release"},
    {"method": "POST", "path": "/api/v1/blood/calibration/scope", "module": "calibration_batch_release"},
    {"method": "POST", "path": "/api/v1/blood/calibration/action", "module": "calibration_batch_release"},
)


class BloodBankHTTPApp:
    """In-process JSON router backing both live HTTP server and unit tests."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        config_path: str | Path | None = None,
        sample_dir: str | Path | None = None,
    ) -> None:
        self.pipeline = BloodBankRAGPipeline(
            db_path=db_path,
            config_path=config_path,
            sample_dir=sample_dir,
        )

    def close(self) -> None:
        self.pipeline.close()

    def dispatch(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        clean_path = path.split("?", 1)[0]
        body = payload or {}
        verb = method.upper()

        try:
            if verb == "GET" and clean_path == "/healthz":
                epoch = self.pipeline.registry_service.current_epoch()
                calib_summary = self.pipeline.calibration_service.summary()
                return 200, {
                    "status": "ok",
                    "service": "blood_bank_rag",
                    "epoch_hash": epoch.epoch_hash,
                    "doc_count": epoch.doc_count,
                    "rule_count": epoch.rule_count,
                    "calibration_batch_id": (calib_summary.get("current_effective_batch") or {}).get("batch_id"),
                    "calibration_plan_hash": (calib_summary.get("active_plan") or {}).get("plan_hash"),
                }

            if verb == "GET" and clean_path == "/routes":
                return 200, {"routes": list(ROUTE_CATALOG)}

            if verb == "POST" and clean_path == "/api/v1/blood/query/resolve":
                turns = body.get("turns", [])
                res = self.pipeline.query_service.resolve_dialog(turns)
                return 200, res.to_dict()

            if verb == "POST" and clean_path == "/api/v1/blood/acl/evaluate":
                role = str(body.get("role", ""))
                docs = body.get("documents") or [d.to_dict() for d in self.pipeline.registry_service.list_documents()]
                rules = body.get("rules") or [r.to_dict() for r in self.pipeline.registry_service.list_acl_rules()]
                batch = self.pipeline.acl_service.prune_for_role(role=role, targets=docs, rules=rules)
                return 200, batch.to_dict()

            if verb == "POST" and clean_path == "/api/v1/blood/sop/check-revision":
                ts = str(body.get("query_timestamp", "2026-10-12T09:30:00Z"))
                records = body.get("records") or [
                    {
                        "doc_id": d.doc_id,
                        "family_id": d.family_id,
                        "version": d.sop_version,
                        "effective_from": d.effective_from,
                        "effective_to": d.effective_to,
                        "status": d.status,
                        "superseded_by": d.superseded_by,
                    }
                    for d in self.pipeline.registry_service.list_documents()
                ]
                batch = self.pipeline.revision_service.filter_active_sops(records=records, query_timestamp=ts)
                return 200, batch.to_dict()

            if verb == "POST" and clean_path == "/api/v1/blood/retrieve/search":
                query_text = str(body.get("query_text", ""))
                query_tokens = body.get("query_tokens", [])
                candidates = body.get("candidates", [])
                top_k = int(body.get("top_k", 4))
                batch = self.pipeline.retriever_service.retrieve(
                    query_text=query_text,
                    query_tokens=query_tokens,
                    candidates=candidates,
                    top_k=top_k,
                )
                return 200, batch.to_dict()

            if verb == "POST" and clean_path == "/api/v1/blood/ground/verify":
                query_text = str(body.get("query_text", ""))
                evidences = body.get("evidences", [])
                draft_sentences = body.get("draft_sentences")
                calib_components = body.get("calibration_components")
                if not calib_components:
                    calib_components = [
                        str(e.get("component", "UNKNOWN")) if isinstance(e, dict) else "UNKNOWN"
                        for e in evidences
                    ]
                snapshot = self.pipeline.calibration_service.begin_report_snapshot(
                    components=calib_components,
                    query_component=body.get("query_component"),
                )
                report = self.pipeline.ground_service.verify_response(
                    query_text=query_text,
                    evidences=evidences,
                    draft_sentences=draft_sentences,
                    calibration_router=snapshot.choice_for,
                    calibration_temperature_override=snapshot.effective_temperature,
                )
                trace = snapshot.build_trace(
                    role=str(body.get("actor_role", "GroundAPI")),
                    query_timestamp=str(body.get("query_timestamp", "")),
                    query_text=query_text,
                    report=report,
                    epoch_hash=self.pipeline.registry_service.current_epoch().epoch_hash,
                )
                if body.get("archive", True):
                    self.pipeline.calibration_service.archive_report(
                        trace,
                        actor_role=str(body.get("actor_role", "GroundAPI")),
                        query_timestamp_utc=str(body.get("query_timestamp", "")),
                        epoch_hash=trace.get("epoch_hash", ""),
                    )
                report = replace(
                    report,
                    calibration_trace=trace,
                    calibration_batch_id=trace["effective_batch_id"],
                    calibration_temperature=trace["effective_temperature"],
                )
                return 200, report.to_dict()

            if verb == "POST" and clean_path == "/api/v1/blood/registry/mutate":
                action = str(body.get("action", "revoke_sop"))
                if action == "revoke_sop":
                    receipt = self.pipeline.revoke_sop(
                        doc_id=str(body["doc_id"]),
                        expected_row_version=int(body["expected_row_version"]),
                        superseded_by=body.get("superseded_by"),
                        new_status=str(body.get("new_status", "REVOKED")),
                        actor_role=str(body.get("actor_role", "TransfusionDirector")),
                    )
                    return 200, receipt.to_dict()
                if action == "mutate_acl":
                    receipt = self.pipeline.mutate_acl(
                        rule_id=str(body["rule_id"]),
                        expected_row_version=int(body["expected_row_version"]),
                        effect=str(body["effect"]),
                        priority=body.get("priority"),
                        actor_role=str(body.get("actor_role", "TransfusionDirector")),
                    )
                    return 200, receipt.to_dict()
                raise BloodBankError(ReasonCode.INVALID_ARGUMENT, f"Unknown registry action: {action!r}")

            if verb == "GET" and clean_path == "/api/v1/blood/audit/trail":
                return 200, self.pipeline.audit_summary()

            if verb == "POST" and clean_path == "/api/v1/blood/pipeline/ask":
                result = self.pipeline.ask(
                    role=str(body.get("role", "LabQC")),
                    turns=list(body.get("turns", [])),
                    query_timestamp=str(body.get("query_timestamp", "2026-10-12T09:30:00Z")),
                    draft_sentences=body.get("draft_sentences"),
                    top_k=int(body.get("top_k", 4)),
                )
                return 200, result

            # ------------------------------------------------- calibration releases
            calib = self.pipeline.calibration_service

            if verb == "GET" and clean_path == "/api/v1/blood/calibration/summary":
                return 200, calib.summary()

            if verb == "GET" and clean_path == "/api/v1/blood/calibration/batches":
                return 200, {"batches": [b.to_dict() for b in calib.list_batches()]}

            if verb == "GET" and clean_path == "/api/v1/blood/calibration/labels":
                return 200, {"labels": [l.to_dict() for l in calib.list_labels()]}

            if verb == "GET" and clean_path == "/api/v1/blood/calibration/releases":
                limit = int(parse_qs(urlparse(path).query).get("limit", ["100"])[0])
                return 200, {"releases": [r.to_dict() for r in calib.list_releases(limit=limit)]}

            if verb == "GET" and clean_path == "/api/v1/blood/calibration/scope":
                query = parse_qs(urlparse(path).query)
                new_id = (query.get("new_batch_id") or query.get("batch_id") or [""])[0]
                old_id = (query.get("old_batch_id") or [""])[0] or None
                if not new_id:
                    decision = calib.active_scope_decision()
                    return 200, decision.to_dict() if decision else {"scope": None}
                decision = calib.adjudicate_scope(new_id, old_id)
                return 200, decision.to_dict()

            if verb == "GET" and clean_path == "/api/v1/blood/calibration/archive":
                query = parse_qs(urlparse(path).query)
                report_id = (query.get("report_id") or [""])[0]
                if report_id:
                    record = calib.get_archive_by_report(report_id)
                    if record is None:
                        raise BloodBankError(
                            ReasonCode.CALIBRATION_BATCH_NOT_FOUND,
                            f"No calibration archive for report {report_id!r}.",
                            {"report_id": report_id},
                        )
                    return 200, record.to_dict()
                limit = int(query.get("limit", ["100"])[0])
                return 200, {"archives": [a.to_dict() for a in calib.list_archives(limit=limit)]}

            if verb == "POST" and clean_path == "/api/v1/blood/calibration/batches/register":
                batch_payload = body.get("batch") or body
                registered = calib.register_batch(batch_payload)
                return 200, registered.to_dict()

            if verb == "POST" and clean_path == "/api/v1/blood/calibration/release":
                batch_ref = body.get("batch") or body.get("batch_id") or body.get("batch_ref")
                if batch_ref is None:
                    raise BloodBankError(ReasonCode.INVALID_ARGUMENT, "Missing batch_id or batch payload.")
                receipt = calib.release_batch(
                    batch_ref,
                    idempotency_key=body.get("idempotency_key") or body.get("idempotencyToken"),
                    actor_role=str(body.get("actor_role", "TransfusionDirector")),
                    interrupt=bool(body.get("interrupt", False)),
                    simulate_failure=bool(body.get("simulate_failure", body.get("fail", False))),
                )
                return 200, receipt.to_dict()

            if verb == "POST" and clean_path == "/api/v1/blood/calibration/retry":
                receipt = calib.retry_release(
                    release_ref=body.get("release_id") or body.get("release_ref"),
                    batch_id=body.get("batch_id"),
                    idempotency_key=body.get("idempotency_key"),
                )
                return 200, receipt.to_dict()

            if verb == "POST" and clean_path == "/api/v1/blood/calibration/labels/withdraw":
                label_ref = body.get("label") or body.get("label_id") or body.get("label_ref")
                if label_ref is None:
                    raise BloodBankError(ReasonCode.INVALID_ARGUMENT, "Missing label_id or label payload.")
                receipt = calib.withdraw_label(
                    label_ref,
                    reason=str(body.get("reason", "Label annotation withdrawn by governance.")),
                    actor_role=str(body.get("actor_role", "TransfusionDirector")),
                )
                return 200, receipt.to_dict()

            if verb == "POST" and clean_path == "/api/v1/blood/calibration/scope":
                decision = calib.adjudicate_scope(
                    new_batch_id=body.get("new_batch_id") or body.get("batch_id"),
                    old_batch_id=body.get("old_batch_id"),
                    min_component_labels=body.get("min_component_labels"),
                )
                return 200, decision.to_dict()

            if verb == "POST" and clean_path == "/api/v1/blood/calibration/action":
                action = str(body.get("action", ""))
                if action == "register_batch":
                    return 200, calib.register_batch(body.get("batch") or body).to_dict()
                if action == "release":
                    receipt = calib.release_batch(
                        body.get("batch_id") or body.get("batch") or body.get("batch_ref"),
                        idempotency_key=body.get("idempotency_key"),
                        interrupt=bool(body.get("interrupt", False)),
                        simulate_failure=bool(body.get("simulate_failure", False)),
                    )
                    return 200, receipt.to_dict()
                if action == "retry":
                    return 200, calib.retry_release(
                        body.get("release_id"),
                        batch_id=body.get("batch_id"),
                        idempotency_key=body.get("idempotency_key"),
                    ).to_dict()
                if action == "withdraw_label":
                    return 200, calib.withdraw_label(
                        body.get("label_id") or body.get("label"),
                        reason=str(body.get("reason", "Label withdrawn.")),
                    ).to_dict()
                if action == "adjudicate_scope":
                    return 200, calib.adjudicate_scope(
                        body.get("new_batch_id") or body.get("batch_id"),
                        body.get("old_batch_id"),
                    ).to_dict()
                if action == "summary":
                    return 200, calib.summary()
                raise BloodBankError(ReasonCode.INVALID_ARGUMENT, f"Unknown calibration action: {action!r}")

            return 404, {"error_code": "NOT_FOUND", "message": f"Route not found: {verb} {clean_path}"}
        except BloodBankError as exc:
            if exc.code == ReasonCode.STALE_VERSION_CONFLICT:
                status = 409
            elif exc.code == ReasonCode.ACL_DENIED:
                status = 403
            elif exc.code in {
                ReasonCode.CALIBRATION_RELEASE_CONFLICT,
                ReasonCode.CALIBRATION_SWITCH_FAILED,
                ReasonCode.CALIBRATION_RETRY_NOT_RECOVERABLE,
                ReasonCode.CALIBRATION_BATCH_UNUSABLE,
            }:
                status = 409
            elif exc.code == ReasonCode.CALIBRATION_BATCH_NOT_FOUND:
                status = 404
            else:
                status = 400
            return status, exc.to_dict()
        except (KeyError, TypeError, ValueError) as exc:
            return 400, {"error_code": ReasonCode.INVALID_ARGUMENT.value, "message": str(exc)}


def make_http_server(host: str, port: int, app: BloodBankHTTPApp) -> ThreadingHTTPServer:
    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, body: dict[str, Any]) -> None:
            encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            status, body = app.dispatch("GET", self.path, None)
            self._send_json(status, body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json(400, {"error_code": "INVALID_JSON", "message": "Malformed JSON body."})
                return
            status, body = app.dispatch("POST", self.path, payload)
            self._send_json(status, body)

    return ThreadingHTTPServer((host, port), _Handler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Blood-bank RAG pure-stdlib HTTP server.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--db-path", default=None)
    args = parser.parse_args(argv)

    app = BloodBankHTTPApp(db_path=args.db_path)
    server = make_http_server(args.host, args.port, app)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
