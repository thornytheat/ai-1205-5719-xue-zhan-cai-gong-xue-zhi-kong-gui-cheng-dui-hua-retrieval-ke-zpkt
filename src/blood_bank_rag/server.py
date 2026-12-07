"""Pure-stdlib ThreadingHTTPServer and zero-port-conflict route dispatcher."""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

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
                return 200, {
                    "status": "ok",
                    "service": "blood_bank_rag",
                    "epoch_hash": epoch.epoch_hash,
                    "doc_count": epoch.doc_count,
                    "rule_count": epoch.rule_count,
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
                report = self.pipeline.ground_service.verify_response(
                    query_text=query_text,
                    evidences=evidences,
                    draft_sentences=draft_sentences,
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

            return 404, {"error_code": "NOT_FOUND", "message": f"Route not found: {verb} {clean_path}"}
        except BloodBankError as exc:
            status = 409 if exc.code == ReasonCode.STALE_VERSION_CONFLICT else (
                403 if exc.code == ReasonCode.ACL_DENIED else 400
            )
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
