# 系统设计文档 · 血站采供血质控规程对话检索与科室权限失效（`blood_bank_rag`）

## 1. 系统定位与架构概览

- 领域：AI/ML - 搜索与推荐
- 核心机制：围绕血站采供血冷链与成分血质控场景（RBC `2-6℃`、FFP `<= -18℃`、血小板 `20-24℃` 水平振荡、NAT/ELISA 双检物理隔离），实现多轮指代消解与 NFKC/UTF-8 字节偏移精确对齐、检索前岗位 ACL 拒绝优先剪枝、半开区间 SOP 修订链失效阻断、SQLite WAL 乐观锁撤销并向三级缓存传播失效哈希、BM25 与稠密语义 Z-Score/RRF/IPS 融合与稳定 LogSumExp、以及温度校准 + 自由能 OOD 拒识与逐句引用核验。
- 使用者与场景：输血科质控员（`LabQC`）、冷链运维员（`ColdChainOps`）、采血护士（`CollectionNurse`）及输血科主任（`TransfusionDirector`）核查冷链超温处置与隔离库审批规程，严防跨岗位越权查询与失效旧版规程引用。
- **业务对象与输出**：对象：输血科质控员多轮冷链异常问询与采供血标准修订链及岗位 ACL；结果：严禁跨岗位越权与失效规程引用的逐句合规核验报告
- **运行与存储基线**：零第三方运行时依赖；持久化采用本地 SQLite WAL 事务与原子 JSON 快照写入，支持只读目录挂载下自动回退临时运行目录。

## 2. 子系统职责与模块边界

各功能子系统采用物理子包隔离，仅通过公开契约（`contracts.py` / `service.py` / `__init__.py`）交互，模块依赖保持严格有向无环图（DAG）。

| 子系统 | 核心职责 | 调用入口 | 关键源码 | 对应测试 |
| --- | --- | --- | --- | --- |
| 冷链多轮问询与偏移解析 | 解析多轮冷链异常指代并输出 NFKC/CJK/希腊字母精确字符与字节偏移 | `POST /api/v1/blood/query/resolve` | `src/blood_bank_rag/coldchain_query_core/contracts.py` `src/blood_bank_rag/coldchain_query_core/query_resolver.py` `src/blood_bank_rag/coldchain_query_core/service.py` | `tests/test_coldchain_query_core.py` |
| 采供血岗位 ACL 剪枝 | 检索前按科室/岗位/密级执行拒绝优先仲裁并缓存策略哈希 | `POST /api/v1/blood/acl/evaluate` | `src/blood_bank_rag/station_role_acl/contracts.py` `src/blood_bank_rag/station_role_acl/role_acl_gate.py` `src/blood_bank_rag/station_role_acl/service.py` | `tests/test_station_role_acl.py` |
| SOP 修订链与半开失效门控 | 基于 `[effective_from, effective_to)` 校验有效期、重叠冲突与替代链 | `POST /api/v1/blood/sop/check-revision` | `src/blood_bank_rag/sop_revision_gate/contracts.py` `src/blood_bank_rag/sop_revision_gate/sop_ttl_gate.py` `src/blood_bank_rag/sop_revision_gate/service.py` | `tests/test_sop_revision_gate.py` |
| BM25+稠密语义双路融合检索 | 在合法有效条款子集上执行 BM25 + 64维语义向量 RRF/Z-Score 融合与稳定 LogSumExp | `POST /api/v1/blood/retrieve/search` | `src/blood_bank_rag/blood_bm25_dense/contracts.py` `src/blood_bank_rag/blood_bm25_dense/dual_retriever.py` `src/blood_bank_rag/blood_bm25_dense/service.py` | `tests/test_blood_bm25_dense.py` |
| 逐句合规核验与 OOD 拒识 | 温度缩放校准置信度、自由能 OOD 拒识与逐句数值/条款引用核验 | `POST /api/v1/blood/ground/verify` | `src/blood_bank_rag/clause_ground_checker/contracts.py` `src/blood_bank_rag/clause_ground_checker/ground_verifier.py` `src/blood_bank_rag/clause_ground_checker/service.py` | `tests/test_clause_ground_checker.py` |
| 血站文档 WAL 注册与失效传播 | SQLite WAL 乐观锁撤销 SOP 或变更 ACL，并联动失效下游三模块缓存 | `POST /api/v1/blood/registry/mutate` | `src/blood_bank_rag/plasma_doc_registry/contracts.py` `src/blood_bank_rag/plasma_doc_registry/doc_wal.py` `src/blood_bank_rag/plasma_doc_registry/service.py` | `tests/test_plasma_doc_registry.py` |
| 合规审计台账与缓存 DAG 核验 | 追加 WAL 审计事件、检验缓存依赖无环拓扑序并导出原子 JSON 清单 | `GET /api/v1/blood/audit/trail` | `src/blood_bank_rag/blood_rag_audit/contracts.py` `src/blood_bank_rag/blood_rag_audit/rag_audit.py` `src/blood_bank_rag/blood_rag_audit/service.py` | `tests/test_blood_rag_audit.py` |
| 置信度校准批次发布与追溯 | 校准批次注册、按成分样本支撑/误差裁定新旧适用范围、标注撤回阻断传播、中断后恰好一次重试、报告逐句置信度与留档同批一致 | `POST /api/v1/blood/calibration/release` `POST /api/v1/blood/calibration/retry` `POST /api/v1/blood/calibration/labels/withdraw` | `src/blood_bank_rag/calibration_batch_release/contracts.py` `src/blood_bank_rag/calibration_batch_release/scope.py` `src/blood_bank_rag/calibration_batch_release/store.py` `src/blood_bank_rag/calibration_batch_release/service.py` | `tests/test_calibration_batch_release.py` |

## 3. 边界条件与可靠性设计

下表汇总系统在数值计算、时间窗口、并发版本、数据隔离及状态同步等关键边界上的工程保护策略：

| 边界场景 | 异常风险与背景 | 工程实现方案 | 代码位置 | 验证测试 |
| --- | --- | --- | --- | --- |
| 规则优先级冲突仲裁 | 同一岗位对同一科室文档同时命中 `ALLOW` 与 `DENY` 规则；直觉处理易导致：按数组遍历顺序覆盖，调整规则先后即翻转权限结果 | 按 `DENY` 优先于 `ALLOW`、再按特异度与优先级确定性排序裁决并报告冲突规则 | `src/blood_bank_rag/station_role_acl/role_acl_gate.py:30` | `tests/test_station_role_acl.py::TestStationRoleAcl::test_deny_overrides_allow_invariant_to_rule_order` |
| 版本生效时间窗重叠控制 (规程换版交接时刻 `t == effective_to` 或新旧版时间区间重叠) | 使用闭区间 `<=` 导致新旧两版同时被召回，或重叠区间随机取旧版 | 强制半开区间 `[effective_from, effective_to)` 与同族重叠扫描，强制高版本胜出且封锁 `SUPERSEDED`/`REVOKED` | `src/blood_bank_rag/sop_revision_gate/sop_ttl_gate.py:89` | `tests/test_sop_revision_gate.py::TestSopRevisionGate::test_half_open_boundary_blocks_old_at_effective_to` |
| 并发更新乐观锁冲突拦截 | 并发提交撤销旧 SOP 或修改 ACL 发生陈旧覆盖；直觉处理易导致：直接 `UPDATE ... WHERE doc_id = ?` 导致旧版本请求覆盖最新状态 | SQLite `BEGIN IMMEDIATE` 事务校验 `WHERE doc_id = ? AND row_version = ?`，失配返回 `STALE_VERSION_CONFLICT` | `src/blood_bank_rag/plasma_doc_registry/doc_wal.py:232` | `tests/test_plasma_doc_registry.py::TestPlasmaDocRegistry::test_optimistic_version_lock_blocks_stale_revocation` |
| 极端得分数值溢出稳定性 | 极值检索打分或校准 Logits 达到 `±800`；直觉处理易导致：直接 `math.exp(x)` 触发 `OverflowError` 或负极大值下 `0/0` | 先减去最大值再求和取对数，与 50 位 `Decimal` 基线误差 `< 1e-6` | `src/blood_bank_rag/blood_bm25_dense/dual_retriever.py:100` | `tests/test_blood_bm25_dense.py::TestBloodBm25Dense::test_stabilized_logsumexp_and_softmax_match_decimal_oracle` |
| 置信度校准与分布外拒识 | 未校准模型对非血站噪声问询输出高置信度幻觉；直觉处理易导致：直接将原始打分当概率放行，ECE 偏高且 OOD 误放行 | 验证集一维搜索拟合温度缩放 `T` 降低 ECE，并用自由能 `-T*LogSumExp` + 领域底线拒绝 OOD | `src/blood_bank_rag/clause_ground_checker/ground_verifier.py:80` | `tests/test_clause_ground_checker.py::TestClauseGroundChecker::test_temperature_scaling_reduces_ece_on_overconfident_logits` |
| 多字节混排与偏移映射保真 | 含全角数字、`℃` 连字、希腊字母 `μL`、组合重音与 Emoji 的问询偏移错位；直觉处理易导致：直接对全文 `NFKC` 后切词导致字符与 UTF-8 字节区间偏移漂移 | 逐簇建立 NFKC 输出到原始 `[char_start, char_end)` 及前缀字节偏移映射表 | `src/blood_bank_rag/coldchain_query_core/query_resolver.py:53` | `tests/test_coldchain_query_core.py::TestColdChainQueryCore::test_nfkc_and_utf8_byte_offsets_preserve_exact_slices` |
| 多路异构分数融合与位置纠偏 | BM25 分值与余弦相似度量纲悬殊且首屏位置偏置；直觉处理易导致：原始分直接相加使 BM25 乘以 100 倍后完全垄断排序 | Welford 单趟 Z-Score 标准化 + RRF 秩融合 + IPS 位置倾向纠偏，对正向缩放完全不变 | `src/blood_bank_rag/blood_bm25_dense/dual_retriever.py:167` | `tests/test_blood_bm25_dense.py::TestBloodBm25Dense::test_fusion_rank_invariant_to_bm25_scale_multiplier` |
| 版本与参数变更缓存自动失效 | 上游撤销 SOP 或变更 ACL 后下游缓存陈旧复用或依赖成环；直觉处理易导致：下游继续返回已撤销条款缓存，或模块互相引用形成策略环 | Kahn 拓扑判环 + 复合 SHA-256 策略纪元哈希失效传播，失配返回 `STALE_POLICY_CACHE` | `src/blood_bank_rag/blood_rag_audit/rag_audit.py:32` | `tests/test_blood_rag_audit.py::TestBloodRagAudit::test_cache_lineage_dag_valid_and_topologically_ordered` |
| 校准批次新旧范围裁定 | 新批整体误差更低但罕见成分标注极少；统一换新会把未证实改善当真，整批沿旧又搁置已验证进步 | 逐成分样本下限 `min_component_labels` + 误差不回退闸门裁定：充足且更优的成分换新，罕见/欠支撑成分保留旧批，计划哈希固化 | `src/blood_bank_rag/calibration_batch_release/scope.py:52` | `tests/test_calibration_batch_release.py::TestScopeAdjudication::test_new_overall_better_but_rare_component_under_support_keeps_old` |
| 发布中断与重试恰好一次 | 切换在提交前中断后，重试若重复执行可能二次移动指针/重复审计；切换失败或进行中时报告与留档可能指向不同批次 | `RELEASING/INTERRUPTED/FAILED/COMPLETED` 状态机 + 指针 CAS 提交 + `committed`/幂等键守卫；报告使用单次不可变快照并写入同一归档轨迹 | `src/blood_bank_rag/calibration_batch_release/service.py:579` | `tests/test_calibration_batch_release.py::TestCalibrationReleaseLifecycle::test_interrupted_release_retry_takes_effect_exactly_once` |
| 标注撤回依赖传播 | 标注撤回后其训练/评估依赖批次仍被路由到新报告，校准可追溯链失效 | 撤回标注即把全部依赖批次置 `BLOCKED`，修复有效指针/活动计划，快照对阻断成分回退有效批并记录 overlay | `src/blood_bank_rag/calibration_batch_release/service.py:454` | `tests/test_calibration_batch_release.py::TestLabelWithdrawalPropagation::test_withdrawing_new_batch_label_blocks_new_batch_and_repairs_pointer` |

## 4. 核心不变式与一致性约束

- 数值精度不变量：`stabilized_logsumexp` 与 `calibrated_softmax` 在 `[800.0, 799.2, -800.0]` 与 `[-800.0, -801.5, -803.0]` 上相对 50 位 `Decimal` 参考基线最大绝对误差 `< 1e-6`。
- 尺度不变性：将任意正倍数 `c > 0` 乘入 BM25 原始分，Z-Score + RRF 融合排序顺序与 `calibrated_prob` 保持完全一致。
- 策略与权限安全不变量：任何未经 ACL 放行或处于 `REVOKED` / `SUPERSEDED` / 失效窗外的文档，在检索打分之前即从候选池剔除，绝不进入 BM25/稠密打分与引用输出。
- 偏移还原不变量：所有 `TokenOffsetSpan` 与 `ColdChainMeasurement` 的 `raw_slice` 必须逐字等于 `raw_text[char_start:char_end]` 且等于 `raw_text.encode('utf-8')[byte_start:byte_end].decode('utf-8')`。
- 校准批次一致性不变量：每份报告的全部逐句置信度所使用的批次都必须来自同一个报告快照的活动范围计划；`compliance_report.calibration_trace`、`calibration_report_archive` 留档行与审计明细中的 `calibration_batch` 必须指向同一有效批次集合；任何 `BLOCKED`/`RELEASING`/`FAILED`/`INTERRUPTED` 批次不得出现在新报告的句子批次中；一次发布的指针切换在重复重试/幂等重放下至多生效一次。

## 5. 运行边界与非目标范围

- 当前版本聚焦纯 CPU 离线可复现的血站规程文本核验，不包含实时温湿度物联网硬件驱动及医院 LIS/HIS 外部网络鉴权协议。
