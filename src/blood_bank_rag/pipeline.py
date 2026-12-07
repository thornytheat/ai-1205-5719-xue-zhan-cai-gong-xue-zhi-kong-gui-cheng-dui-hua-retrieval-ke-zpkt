"""End-to-end blood-bank cold-chain RAG compliance pipeline orchestrating 7 subpackages."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from blood_bank_rag.blood_bm25_dense import BloodDualRetrieverService, ClauseCandidate
from blood_bank_rag.blood_rag_audit import BloodRagAuditService
from blood_bank_rag.clause_ground_checker import ClauseGroundCheckerService, GroundedEvidence
from blood_bank_rag.coldchain_query_core import ColdChainQueryService
from blood_bank_rag.core import load_json_file, load_policy_config
from blood_bank_rag.plasma_doc_registry import PlasmaDocRegistryService, RegistryMutationReceipt
from blood_bank_rag.sop_revision_gate import SopRevisionGateService, SopRevisionMeta
from blood_bank_rag.station_role_acl import DocumentAclTarget, StationRoleAclService


def _default_sample_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "sample_data"


class BloodBankRAGPipeline:
    """Orchestrates query resolution, ACL pruning, SOP TTL gating, dual retrieval, grounding, and audit."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        config_path: str | Path | None = None,
        sample_dir: str | Path | None = None,
        auto_seed: bool = True,
    ) -> None:
        self.config = load_policy_config(config_path)
        self.sample_dir = Path(sample_dir) if sample_dir else _default_sample_dir()
        resolved_db = Path(
            db_path or os.environ.get("BLOOD_RAG_DB_PATH") or "/tmp/blood_bank_rag.sqlite3"
        )

        self.query_service = ColdChainQueryService()
        self.acl_service = StationRoleAclService()
        self.revision_service = SopRevisionGateService()
        self.retriever_service = BloodDualRetrieverService(
            retrieval_config=self.config.get("retrieval", {}),
        )
        self.ground_service = ClauseGroundCheckerService(
            grounding_config=self.config.get("grounding", {}),
        )
        self.audit_service = BloodRagAuditService(resolved_db)
        self.registry_service = PlasmaDocRegistryService(
            db_path=resolved_db,
            code_version=str(self.config.get("code_version", "blood_bank_rag-0.1.0")),
            acl_service=self.acl_service,
            revision_service=self.revision_service,
            retriever_service=self.retriever_service,
            audit_service=self.audit_service,
        )
        if auto_seed:
            self.seed_default_data()

    def close(self) -> None:
        self.registry_service.close()
        self.audit_service.close()

    def seed_default_data(self) -> dict[str, Any]:
        corpus_path = self.sample_dir / "blood_sop_corpus.json"
        acl_path = self.sample_dir / "acl_revocation_scenarios.json"
        corpus = load_json_file(corpus_path) if corpus_path.is_file() else {"documents": []}
        acl_data = load_json_file(acl_path) if acl_path.is_file() else {"acl_policies": []}
        snap = self.registry_service.seed_from_dicts(
            documents=corpus.get("documents", []),
            acl_rules=acl_data.get("acl_policies", []),
        )
        return snap.to_dict()

    def ask(
        self,
        role: str,
        turns: list[dict[str, Any]],
        query_timestamp: str = "2026-10-12T09:30:00Z",
        draft_sentences: list[str] | None = None,
        top_k: int = 4,
    ) -> dict[str, Any]:
        """Run complete multi-turn QC RAG compliance check and log to audit trail."""
        resolved_query = self.query_service.resolve_dialog(turns)
        docs = self.registry_service.list_documents()
        rules = self.registry_service.list_acl_rules()
        epoch = self.registry_service.current_epoch()

        # Step 1: Pre-retrieval ACL pruning
        acl_targets = [
            DocumentAclTarget(
                doc_id=d.doc_id,
                department=d.department,
                sensitivity=d.sensitivity,
                allowed_roles=d.allowed_roles,
                clause_ids=tuple(str(c["clause_id"]) for c in d.clauses),
            )
            for d in docs
        ]
        from blood_bank_rag.station_role_acl import AclRule

        acl_rules = [
            AclRule(
                rule_id=r.rule_id,
                role=r.role,
                department=r.department,
                sensitivity=r.sensitivity,
                effect=r.effect,
                priority=r.priority,
            )
            for r in rules
        ]
        acl_batch = self.acl_service.prune_for_role(
            role=role,
            targets=acl_targets,
            rules=acl_rules,
            policy_hash=epoch.acl_hash,
            require_active_hash=epoch.acl_hash,
        )

        # Step 2: Half-open SOP revision TTL gate
        rev_metas = [
            SopRevisionMeta(
                doc_id=d.doc_id,
                family_id=d.family_id,
                version=d.sop_version,
                effective_from=d.effective_from,
                effective_to=d.effective_to,
                status=d.status,
                superseded_by=d.superseded_by,
            )
            for d in docs
        ]
        rev_batch = self.revision_service.filter_active_sops(
            records=rev_metas,
            query_timestamp=query_timestamp,
            revision_hash=epoch.revision_hash,
            require_active_hash=epoch.revision_hash,
        )

        # Intersection of ACL-allowed AND Revision-eligible documents BEFORE retrieval
        allowed_set = set(acl_batch.allowed_doc_ids)
        eligible_set = set(rev_batch.eligible_doc_ids)
        permitted_docs = [d for d in docs if d.doc_id in allowed_set and d.doc_id in eligible_set]

        # If query targets a specific component (e.g. NAT_ELISA) and all docs for that component were ACL-denied,
        # keep candidate pool strict so unauthorized clauses are never leaked into retrieval.
        candidates: list[ClauseCandidate] = []
        slot_pos = 1
        for doc in permitted_docs:
            for cl in doc.clauses:
                candidates.append(
                    ClauseCandidate(
                        clause_id=str(cl["clause_id"]),
                        doc_id=doc.doc_id,
                        family_id=doc.family_id,
                        component=doc.component,
                        department=doc.department,
                        section=str(cl.get("section", "")),
                        text=str(cl["text"]),
                        exposure_position=slot_pos,
                    )
                )
                slot_pos += 1

        # Detect if query's detected component has docs in registry that were all blocked by ACL or SOP revision/TTL
        component_blocked_by_policy = False
        if resolved_query.detected_component != "UNKNOWN":
            matching_component_docs = [
                d for d in docs if d.component == resolved_query.detected_component
            ]
            if matching_component_docs and not any(
                d.doc_id in allowed_set and d.doc_id in eligible_set
                for d in matching_component_docs
            ):
                component_blocked_by_policy = True
                candidates = []

        retrieval_batch = self.retriever_service.retrieve(
            query_text=resolved_query.resolved_text,
            query_tokens=resolved_query.query_terms,
            candidates=candidates,
            top_k=top_k,
            epoch_hash=epoch.epoch_hash,
            require_active_epoch=epoch.epoch_hash,
        )

        evidences = [
            GroundedEvidence(
                clause_id=item.clause_id,
                doc_id=item.doc_id,
                component=item.component,
                section=item.section,
                text=item.text,
                bm25_raw=item.bm25_raw,
                dense_cosine=item.dense_cosine,
                fused_score=item.fused_score,
            )
            for item in retrieval_batch.results
        ]
        grounding_report = self.ground_service.verify_response(
            query_text=resolved_query.resolved_text,
            evidences=evidences,
            draft_sentences=draft_sentences,
            blocked_by_policy=component_blocked_by_policy or (len(candidates) == 0),
        )

        cited_docs = sorted({
            v.cited_doc_id for v in grounding_report.sentence_verdicts if v.cited_doc_id
        })
        blocked_docs = sorted(set(acl_batch.denied_doc_ids) | set(rev_batch.blocked_doc_ids))
        self.audit_service.record_event(
            event_type="COMPLIANCE_QUERY",
            actor_role=role,
            policy_epoch_hash=epoch.epoch_hash,
            decision_status=grounding_report.overall_status,
            cited_doc_ids=cited_docs,
            blocked_doc_ids=blocked_docs,
            detail=f"component={resolved_query.detected_component}, grounded_ratio={grounding_report.grounded_ratio}",
            created_at_utc=query_timestamp,
        )

        return {
            "role": role,
            "query_timestamp": query_timestamp,
            "epoch": epoch.to_dict(),
            "resolved_query": resolved_query.to_dict(),
            "acl_pruning": acl_batch.to_dict(),
            "revision_gate": rev_batch.to_dict(),
            "retrieval": retrieval_batch.to_dict(),
            "compliance_report": grounding_report.to_dict(),
        }

    def revoke_sop(
        self,
        doc_id: str,
        expected_row_version: int,
        superseded_by: str | None = None,
        new_status: str = "REVOKED",
        actor_role: str = "TransfusionDirector",
    ) -> RegistryMutationReceipt:
        return self.registry_service.revoke_sop(
            doc_id=doc_id,
            expected_row_version=expected_row_version,
            superseded_by=superseded_by,
            new_status=new_status,
            actor_role=actor_role,
        )

    def mutate_acl(
        self,
        rule_id: str,
        expected_row_version: int,
        effect: str,
        priority: int | None = None,
        actor_role: str = "TransfusionDirector",
    ) -> RegistryMutationReceipt:
        return self.registry_service.mutate_acl_rule(
            rule_id=rule_id,
            expected_row_version=expected_row_version,
            effect=effect,
            priority=priority,
            actor_role=actor_role,
        )

    def audit_summary(self, export_path: str | Path | None = None) -> dict[str, Any]:
        return self.audit_service.summarize(export_path=export_path).to_dict()
