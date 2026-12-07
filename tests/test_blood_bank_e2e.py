"""End-to-end integration tests for pipeline, HTTP dispatcher, CLI, and /work:ro fallback."""

from __future__ import annotations

import contextlib
import io
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

from blood_bank_rag.cli import main as cli_main
from blood_bank_rag.core import BloodBankError, ReasonCode, load_json_file, resolve_writable_path
from blood_bank_rag.pipeline import BloodBankRAGPipeline
from blood_bank_rag.server import BloodBankHTTPApp


class TestBloodBankE2E(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="blood_e2e_test_")
        self.db_path = Path(self._tmp.name) / "e2e.sqlite3"
        self.pipe = BloodBankRAGPipeline(db_path=self.db_path)

    def tearDown(self) -> None:
        self.pipe.close()
        self._tmp.cleanup()

    def test_e2e_multiturn_rbc_query_cites_only_active_v2_and_grounds_all_sentences(self) -> None:
        scenarios = load_json_file(self.pipe.sample_dir / "coldchain_dialog_queries.json")["scenarios"]
        rbc_scen = scenarios[0]
        res = self.pipe.ask(
            role=rbc_scen["role"],
            turns=rbc_scen["turns"],
            query_timestamp=rbc_scen["timestamp"],
        )
        self.assertEqual(res["resolved_query"]["detected_component"], "RBC")
        self.assertTrue(res["resolved_query"]["anaphora_resolved"])
        self.assertIn("SOP-RBC-CC-01-V2", res["revision_gate"]["eligible_doc_ids"])
        self.assertIn("SOP-RBC-CC-01-V1", res["revision_gate"]["blocked_doc_ids"])
        self.assertEqual(res["compliance_report"]["overall_status"], "COMPLIANT_GROUNDED")
        for verdict in res["compliance_report"]["sentence_verdicts"]:
            self.assertNotEqual(verdict["cited_doc_id"], "SOP-RBC-CC-01-V1")

    def test_e2e_collection_nurse_blocked_from_nat_elisa_quarantine_docs(self) -> None:
        scenarios = load_json_file(self.pipe.sample_dir / "coldchain_dialog_queries.json")["scenarios"]
        acl_scen = scenarios[2]
        res = self.pipe.ask(
            role=acl_scen["role"],
            turns=acl_scen["turns"],
            query_timestamp=acl_scen["timestamp"],
        )
        self.assertIn("SOP-NAT-QUAR-01-V3", res["acl_pruning"]["denied_doc_ids"])
        self.assertEqual(res["retrieval"]["candidate_count"], 0)
        self.assertEqual(res["compliance_report"]["overall_status"], "ACL_OR_TTL_BLOCKED")

    def test_e2e_revocation_invalidates_downstream_and_blocks_subsequent_citations(self) -> None:
        res_before = self.pipe.ask(
            role="ColdChainOps",
            turns=[{"turn_id": 1, "text": "单采血小板振荡停摆超过2小时如何检测？"}],
            query_timestamp="2026-10-12T10:00:00Z",
        )
        self.assertEqual(res_before["compliance_report"]["overall_status"], "COMPLIANT_GROUNDED")

        receipt = self.pipe.revoke_sop("SOP-PLT-AGIT-01-V2", expected_row_version=1, new_status="REVOKED")
        self.assertEqual(receipt.new_row_version, 2)

        res_after = self.pipe.ask(
            role="ColdChainOps",
            turns=[{"turn_id": 1, "text": "单采血小板振荡停摆超过2小时如何检测？"}],
            query_timestamp="2026-10-12T10:05:00Z",
        )
        self.assertIn("SOP-PLT-AGIT-01-V2", res_after["revision_gate"]["blocked_doc_ids"])
        self.assertEqual(res_after["compliance_report"]["overall_status"], "ACL_OR_TTL_BLOCKED")

    def test_http_app_dispatch_covers_health_routes_and_modules(self) -> None:
        app = BloodBankHTTPApp(db_path=Path(self._tmp.name) / "http.sqlite3")
        try:
            code, health = app.dispatch("GET", "/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")

            code, routes = app.dispatch("GET", "/routes")
            self.assertEqual(code, 200)
            self.assertGreaterEqual(len(routes["routes"]), 9)

            code, ask_res = app.dispatch(
                "POST",
                "/api/v1/blood/pipeline/ask",
                {
                    "role": "LabQC",
                    "turns": [{"turn_id": 1, "text": "FFP 在 37℃ 水浴融化后 2-6℃ 保存多久？"}],
                    "query_timestamp": "2026-10-12T10:00:00Z",
                },
            )
            self.assertEqual(code, 200)
            self.assertEqual(ask_res["compliance_report"]["overall_status"], "COMPLIANT_GROUNDED")

            # Stale optimistic version returns HTTP 409
            code1, _ = app.dispatch(
                "POST",
                "/api/v1/blood/registry/mutate",
                {"action": "revoke_sop", "doc_id": "SOP-RBC-CC-01-V2", "expected_row_version": 1},
            )
            self.assertEqual(code1, 200)
            code2, err_body = app.dispatch(
                "POST",
                "/api/v1/blood/registry/mutate",
                {"action": "revoke_sop", "doc_id": "SOP-RBC-CC-01-V2", "expected_row_version": 1},
            )
            self.assertEqual(code2, 409)
            self.assertEqual(err_body["error_code"], ReasonCode.STALE_VERSION_CONFLICT.value)
        finally:
            app.close()

    def test_cli_demo_and_degraded_commands_succeed(self) -> None:
        demo_out = io.StringIO()
        with contextlib.redirect_stdout(demo_out):
            self.assertEqual(cli_main(["demo"]), 0)
        demo_payload = json.loads(demo_out.getvalue())
        self.assertEqual(demo_payload["mode"], "demo")
        self.assertEqual(len(demo_payload["scenarios"]), 2)

        deg_out = io.StringIO()
        with contextlib.redirect_stdout(deg_out):
            self.assertEqual(cli_main(["degraded"]), 0)
        deg_payload = json.loads(deg_out.getvalue())
        self.assertEqual(deg_payload["mode"], "degraded")
        self.assertEqual(
            deg_payload["stale_optimistic_lock_error"]["error_code"],
            ReasonCode.STALE_VERSION_CONFLICT.value,
        )

    def test_http_module_endpoints_and_cli_inspect_work_end_to_end(self) -> None:
        app = BloodBankHTTPApp(db_path=Path(self._tmp.name) / "http_all.sqlite3")
        try:
            c1, q_res = app.dispatch(
                "POST",
                "/api/v1/blood/query/resolve",
                {"turns": [{"turn_id": 1, "text": "RBC ２～６℃ 超温至 9℃"}]},
            )
            self.assertEqual(c1, 200)
            self.assertEqual(q_res["detected_component"], "RBC")

            c2, acl_res = app.dispatch("POST", "/api/v1/blood/acl/evaluate", {"role": "CollectionNurse"})
            self.assertEqual(c2, 200)
            self.assertIn("SOP-NAT-QUAR-01-V3", acl_res["denied_doc_ids"])

            c3, rev_res = app.dispatch(
                "POST",
                "/api/v1/blood/sop/check-revision",
                {"query_timestamp": "2026-10-12T09:30:00Z"},
            )
            self.assertEqual(c3, 200)
            self.assertIn("SOP-RBC-CC-01-V1", rev_res["blocked_doc_ids"])

            c4, audit_res = app.dispatch("GET", "/api/v1/blood/audit/trail")
            self.assertEqual(c4, 200)
            self.assertTrue(audit_res["dag_valid"])
        finally:
            app.close()

        inspect_out = io.StringIO()
        with contextlib.redirect_stdout(inspect_out):
            self.assertEqual(cli_main(["--db-path", str(self.db_path), "inspect"]), 0)
        inspected = json.loads(inspect_out.getvalue())
        self.assertGreaterEqual(len(inspected["documents"]), 8)

    def test_readonly_mount_fallback_resolves_writable_path(self) -> None:
        ro_dir = Path(self._tmp.name) / "ro_mount"
        ro_dir.mkdir(parents=True, exist_ok=True)
        ro_target = ro_dir / "state.sqlite3"
        if os.geteuid() != 0:
            ro_dir.chmod(stat.S_IRUSR | stat.S_IXUSR)
            try:
                resolved = resolve_writable_path(ro_target)
                self.assertNotEqual(resolved.parent, ro_dir)
                pipe = BloodBankRAGPipeline(db_path=ro_target)
                try:
                    self.assertGreater(pipe.registry_service.current_epoch().doc_count, 0)
                finally:
                    pipe.close()
            finally:
                ro_dir.chmod(stat.S_IRWXU)
        else:
            # Root user bypasses POSIX chmod; verify fallback path utility deterministically
            resolved = resolve_writable_path(ro_target)
            self.assertTrue(resolved.name == "state.sqlite3")


if __name__ == "__main__":
    unittest.main()
