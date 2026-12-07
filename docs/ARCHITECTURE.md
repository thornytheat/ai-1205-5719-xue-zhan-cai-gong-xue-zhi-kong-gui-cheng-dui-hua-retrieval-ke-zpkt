# 架构与核心设计 · blood_bank_rag — 血站采供血质控规程对话检索与权限失效引擎

- **运行栈**：Python 3.11 标准库（CLI + HTTP JSON API + SQLite WAL）
- **核心机制**：围绕血站采供血冷链与成分血质控场景（RBC `2-6℃`、FFP `<= -18℃`、血小板 `20-24℃` 水平振荡、NAT/ELISA 双检物理隔离），实现多轮指代消解与 NFKC/UTF-8 字节偏移精确对齐、检索前岗位 ACL 拒绝优先剪枝、半开区间 SOP 修订链失效阻断、SQLite WAL 乐观锁撤销并向三级缓存传播失效哈希、BM25 与稠密语义 Z-Score/RRF/IPS 融合与稳定 LogSumExp、以及温度校准 + 自由能 OOD 拒识与逐句引用核验。
- **业务场景**：输血科质控员（`LabQC`）、冷链运维员（`ColdChainOps`）、采血护士（`CollectionNurse`）及输血科主任（`TransfusionDirector`）核查冷链超温处置与隔离库审批规程，严防跨岗位越权查询与失效旧版规程引用。

## 子系统与模块边界

| 子系统 | 核心职责 | 核心源码 | 单元测试 |
| --- | --- | --- | --- |
| `冷链多轮问询与偏移解析` | 解析多轮冷链异常指代并输出 NFKC/CJK/希腊字母精确字符与字节偏移 | `src/blood_bank_rag/coldchain_query_core/contracts.py` `src/blood_bank_rag/coldchain_query_core/query_resolver.py` `src/blood_bank_rag/coldchain_query_core/service.py` | `tests/test_coldchain_query_core.py` |
| `采供血岗位 ACL 剪枝` | 检索前按科室/岗位/密级执行拒绝优先仲裁并缓存策略哈希 | `src/blood_bank_rag/station_role_acl/contracts.py` `src/blood_bank_rag/station_role_acl/role_acl_gate.py` `src/blood_bank_rag/station_role_acl/service.py` | `tests/test_station_role_acl.py` |
| 基于 `[effective_from, effective_to)` 校验有效期、重叠冲突与替代链 | `POST /api/v1/blood/sop/check-revision` | `src/blood_bank_rag/sop_revision_gate/contracts.py` `src/blood_bank_rag/sop_revision_gate/sop_ttl_gate.py` `src/blood_bank_rag/sop_revision_gate/service.py` | `tests/test_sop_revision_gate.py` |
| `BM25+稠密语义双路融合检索` | 在合法有效条款子集上执行 BM25 + 64维语义向量 RRF/Z-Score 融合与稳定 LogSumExp | `src/blood_bank_rag/blood_bm25_dense/contracts.py` `src/blood_bank_rag/blood_bm25_dense/dual_retriever.py` `src/blood_bank_rag/blood_bm25_dense/service.py` | `tests/test_blood_bm25_dense.py` |
| `逐句合规核验与 OOD 拒识` | 温度缩放校准置信度、自由能 OOD 拒识与逐句数值/条款引用核验 | `src/blood_bank_rag/clause_ground_checker/contracts.py` `src/blood_bank_rag/clause_ground_checker/ground_verifier.py` `src/blood_bank_rag/clause_ground_checker/service.py` | `tests/test_clause_ground_checker.py` |
| `血站文档 WAL 注册与失效传播` | SQLite WAL 乐观锁撤销 SOP 或变更 ACL，并联动失效下游三模块缓存 | `src/blood_bank_rag/plasma_doc_registry/contracts.py` `src/blood_bank_rag/plasma_doc_registry/doc_wal.py` `src/blood_bank_rag/plasma_doc_registry/service.py` | `tests/test_plasma_doc_registry.py` |
| `合规审计台账与缓存 DAG 核验` | 追加 WAL 审计事件、检验缓存依赖无环拓扑序并导出原子 JSON 清单 | `src/blood_bank_rag/blood_rag_audit/contracts.py` `src/blood_bank_rag/blood_rag_audit/rag_audit.py` `src/blood_bank_rag/blood_rag_audit/service.py` | `tests/test_blood_rag_audit.py` |
| `置信度校准批次发布与追溯` | 批次注册、分成分新旧适用范围裁定（罕见成分样本下限）、标注撤回依赖阻断、中断后恰好一次重试、报告逐句置信度与留档同批一致 | `src/blood_bank_rag/calibration_batch_release/contracts.py` `src/blood_bank_rag/calibration_batch_release/scope.py` `src/blood_bank_rag/calibration_batch_release/store.py` `src/blood_bank_rag/calibration_batch_release/service.py` | `tests/test_calibration_batch_release.py` |

## 关键工程约束与不变量

| 约束编号 | 边界场景与工程实现 | 实现位置 | 回归测试 |
| --- | --- | --- | --- |
| INV-01 | 同一岗位对同一科室文档同时命中 `ALLOW` 与 `DENY` 规则：按 `DENY` 优先于 `ALLOW`、再按特异度与优先级确定性排序裁决并报告冲突规则 | `src/blood_bank_rag/station_role_acl/role_acl_gate.py:30` | `tests/test_station_role_acl.py::TestStationRoleAcl::test_deny_overrides_allow_invariant_to_rule_order` |
| INV-02 | 规程换版交接时刻 `t == effective_to` 或新旧版时间区间重叠：强制半开区间 `[effective_from, effective_to)` 与同族重叠扫描，强制高版本胜出且封锁 `SUPERSEDED`/`REVOKED` | `src/blood_bank_rag/sop_revision_gate/sop_ttl_gate.py:89` | `tests/test_sop_revision_gate.py::TestSopRevisionGate::test_half_open_boundary_blocks_old_at_effective_to` |
| INV-03 | 并发提交撤销旧 SOP 或修改 ACL 发生陈旧覆盖：SQLite `BEGIN IMMEDIATE` 事务校验 `WHERE doc_id = ? AND row_version = ?`，失配返回 `STALE_VERSION_CONFLICT` | `src/blood_bank_rag/plasma_doc_registry/doc_wal.py:232` | `tests/test_plasma_doc_registry.py::TestPlasmaDocRegistry::test_optimistic_version_lock_blocks_stale_revocation` |
| INV-04 | 极值检索打分或校准 Logits 达到 `±800`：先减去最大值再求和取对数，与 50 位 `Decimal` 基线误差 `< 1e-6` | `src/blood_bank_rag/blood_bm25_dense/dual_retriever.py:100` | `tests/test_blood_bm25_dense.py::TestBloodBm25Dense::test_stabilized_logsumexp_and_softmax_match_decimal_oracle` |
| INV-05 | 未校准模型对非血站噪声问询输出高置信度幻觉：验证集一维搜索拟合温度缩放 `T` 降低 ECE，并用自由能 `-T*LogSumExp` + 领域底线拒绝 OOD | `src/blood_bank_rag/clause_ground_checker/ground_verifier.py:80` | `tests/test_clause_ground_checker.py::TestClauseGroundChecker::test_temperature_scaling_reduces_ece_on_overconfident_logits` |
| INV-06 | 含全角数字、`℃` 连字、希腊字母 `μL`、组合重音与 Emoji 的问询偏移错位：逐簇建立 NFKC 输出到原始 `[char_start, char_end)` 及前缀字节偏移映射表 | `src/blood_bank_rag/coldchain_query_core/query_resolver.py:53` | `tests/test_coldchain_query_core.py::TestColdChainQueryCore::test_nfkc_and_utf8_byte_offsets_preserve_exact_slices` |
| INV-07 | BM25 分值与余弦相似度量纲悬殊且首屏位置偏置：Welford 单趟 Z-Score 标准化 + RRF 秩融合 + IPS 位置倾向纠偏，对正向缩放完全不变 | `src/blood_bank_rag/blood_bm25_dense/dual_retriever.py:167` | `tests/test_blood_bm25_dense.py::TestBloodBm25Dense::test_fusion_rank_invariant_to_bm25_scale_multiplier` |
| INV-08 | 上游撤销 SOP 或变更 ACL 后下游缓存陈旧复用或依赖成环：Kahn 拓扑判环 + 复合 SHA-256 策略纪元哈希失效传播，失配返回 `STALE_POLICY_CACHE` | `src/blood_bank_rag/blood_rag_audit/rag_audit.py:32` | `tests/test_blood_rag_audit.py::TestBloodRagAudit::test_cache_lineage_dag_valid_and_topologically_ordered` |
| INV-09 | 新校准批整体误差更低但罕见成分标注太少：逐成分样本下限与误差不回退闸门裁定分成分范围，欠支撑成分保留旧批，不把未证实改善当真 | `src/blood_bank_rag/calibration_batch_release/scope.py:52` | `tests/test_calibration_batch_release.py::TestScopeAdjudication::test_new_overall_better_but_rare_component_under_support_keeps_old` |
| INV-10 | 发布中断/失败后重试重复生效：状态机 + 指针 CAS + `committed`/幂等键保证切换至多一次，重复重试返回 `applied=False` 回放回执 | `src/blood_bank_rag/calibration_batch_release/service.py:704` | `tests/test_calibration_batch_release.py::TestCalibrationReleaseLifecycle::test_interrupted_release_retry_takes_effect_exactly_once` |
| INV-11 | 切换失败/进行中或标注撤回时报告与留档批次错位、依赖撤回标注的批次仍服务新报告：单次报告快照驱动逐句路由并写入同一归档轨迹，撤回即阻断依赖批次并回退有效指针 | `src/blood_bank_rag/calibration_batch_release/service.py:863` | `tests/test_calibration_batch_release.py::TestPipelineReportTraceability::test_interrupted_switch_report_and_archive_stay_on_old_batch` |
