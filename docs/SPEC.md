# 血站采供血质控规程对话检索与权限失效引擎技术规格 (`SPEC.md`)

## 1. 系统边界与数据契约

本系统仅依赖 Python 3.11 标准库运行，核心数据在 SQLite WAL（`PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;`）与原子 JSON 文件之间流转；当运行目录处于只读挂载（如 `/work:ro`）时，`core.plasma_sqlite.resolve_writable_path` 自动回退至系统临时目录的命名空间子目录。

### 1.1 岗位角色与血站成分阈值

| 角色枚举 | 科室范围 | 默认可访问密级 |
|---|---|---|
| `CollectionNurse` | 采血科 (`Collection`) | `STANDARD`（显式拒绝 `LAB_RESTRICTED` 与 `DIRECTOR_RESTRICTED`） |
| `ColdChainOps` | 冷链运维 (`ColdChain`) | `STANDARD`、`LAB_RESTRICTED`（显式拒绝 `DIRECTOR_RESTRICTED`） |
| `LabQC` | 质控检验 (`ComponentLab` / `QualityAssurance`) | `STANDARD`、`LAB_RESTRICTED`、`DIRECTOR_RESTRICTED`（仅复检录入，不得越权单人解锁） |
| `TransfusionDirector` | 输血科主任 (`*`) | 全部现行有效规程 |

成分血基础冷链阈值（`configs/blood_bank_policy.json`）：
- **RBC（悬浮红细胞）**：`[2.0, 6.0] °C`，单次超温上限 `30 分钟`，核心温度 `<= 0 °C` 直接判定报废。
- **FFP（新鲜冰冻血浆）**：`<= -18.0 °C`，`37 °C` 水浴融化后 `2-6 °C` 暂存不超过 `24 小时`。
- **Platelets（单采血小板）**：`[20.0, 24.0] °C` 持续水平振荡（`50-70 rpm`），停摆上限 `2 小时`，保存期 `<= 5 天`。

## 2. 数学公式与数值容限

1. **NFKC 字符与 UTF-8 字节偏移对齐（``）**
   设原串码点序列为 $c_0 \dots c_{n-1}$，构造字节前缀数组 $B_i = \sum_{j<i} |\text{encode}_{\text{utf8}}(c_j)|$。先将基础字符与其后继组合附加符（Unicode 类别 `Mn`/`Mc`）聚簇为原串区间 $[s, e)$，再执行 NFKC 映射；规范化后第 $k$ 个字符反查原串 $[s_k, e_k)$ 与字节区间 $[B_{s_k}, B_{e_k})$。

2. **Welford 单趟标准化与 RRF + IPS 双路融合（``）**
   设合法有效候选条款数 $N$：
   - Welford 单趟计算方差 $\sigma^2 = \frac{1}{N}\sum_{i=1}^N (x_i - \mu)^2$，当 $\sigma^2 \le 10^{-15}$ 时令 $z_i = 0$，否则 $z_i = \frac{x_i - \mu}{\sqrt{\sigma^2 + \epsilon}}$（$\epsilon = 10^{-9}$）。
   - 秩融合：$\text{RRF}_i = \frac{1}{k_{\text{rrf}} + r^{\text{bm25}}_i} + \frac{1}{k_{\text{rrf}} + r^{\text{dense}}_i}$（$k_{\text{rrf}} = 60$）。
   - 位置倾向纠偏：$\text{IPS}_i = 1 + \alpha \ln(1 + \max(0, \text{pos}_i - 1))$（$\alpha = 0.35$）。
   - 融合得分：$S_i = \left(0.55(w_b z^{\text{bm25}}_i + w_d z^{\text{dense}}_i) + 25.0 \cdot \text{RRF}_i\right) \cdot \text{IPS}_i$。

3. **稳定 LogSumExp 与温度校准 Softmax（``）**
   $$\text{LogSumExp}(x) = m + \ln \sum_i \exp(x_i - m), \quad m = \max_i x_i$$
   $$p_i = \exp\left(\frac{x_i}{\tau} - \text{LogSumExp}\left(\frac{x}{\tau}\right)\right)$$
   相对 50 位 `decimal.Decimal` 高精度参考基线误差容限：`atol = 1e-6`。

4. **温度校准 ECE 与自由能 OOD 拒识（``）**
   - 预期校准误差：$\text{ECE} = \sum_{b=1}^{10} \frac{|B_b|}{N} |\text{acc}(B_b) - \text{conf}(B_b)|$，通过一维网格精搜最小化验证集二元对数似然 NLL 确定温度标量 $T$。
   - 自由能分数：$E(q) = -T \cdot \text{LogSumExp}\left(\frac{z(q)}{T}\right)$；结合领域提示词与最大余弦相似度底线，超出阈值即返回 `OOD_OUT_OF_SCOPE`。

## 3. 状态迁移、半开区间与失效传播

- **半开区间门控（``）**：规程生效判据为 `effective_from <= query_utc < effective_to`（`effective_to is None` 视为 $+\infty$）。任何标记为 `REVOKED`、`SUPERSEDED` 或存在 `superseded_by` 的文档均被直接阻断；同一 `family_id` 存在区间重叠时自动记录 `RevisionOverlapConflict` 并仅放行最高版本。
- **乐观版本锁（``）**：`sop_documents` 与 `acl_policies` 表均维护单调递增 `row_version`；提交语句附带 `WHERE ... AND row_version = expected_row_version`，`rowcount != 1` 时回滚并抛出 `STALE_VERSION_CONFLICT`。
- **缓存依赖 DAG 与策略纪元传播（``）**：
  `plasma_doc_registry` $\to$ `{station_role_acl, sop_revision_gate, blood_bm25_dense}` $\to$ `clause_ground_checker`。每次撤销 SOP 或调整 ACL 后重算复合 SHA-256 纪元哈希并同步清空下游三模块缓存，同时写入 `blood_rag_audit` SQLite WAL 台账。

## 4. 退化与异常原因码表

| 原因码 | 触发条件 | HTTP 状态 |
|---|---|---|
| `OK` | 全部句子通过条款引用与数值一致性核验 | `200` |
| `ACL_DENIED` | 非法血站岗位枚举或权限校验拒绝 | `403` |
| `SOP_SUPERSEDED` / `SOP_REVOKED` | 引用规程已被新版替代或人工撤销 | `200`（门控阻断列表） |
| `SOP_NOT_EFFECTIVE` | 查询时刻位于半开区间 `[effective_from, effective_to)` 之外 | `200`（门控阻断列表） |
| `STALE_VERSION_CONFLICT` | 乐观锁 `expected_row_version` 落后于 WAL 当前版本 | `409` |
| `STALE_POLICY_CACHE` | 调用方携带过时策略纪元哈希 | `400` |
| `OOD_OUT_OF_SCOPE` | 问询偏离血站质控分布且自由能/相似度越界 | `200`（拒识报告） |
| `UNGROUNDED_CLAIM` | 输出句子缺乏有效条款支撑或数值阈值矛盾 | `200`（核验拦截） |
| `EMPTY_QUERY` / `INVALID_ARGUMENT` | 空问询、空文本或非法时间戳/区间参数 | `400` |
| `CALIBRATION_BATCH_NOT_FOUND` | 校准批次或发布尝试未注册 | `404` |
| `CALIBRATION_BATCH_UNUSABLE` | 校准批次因依赖标注撤回等原因不可用于新报告 | `409` |
| `CALIBRATION_RELEASE_CONFLICT` | 同批次存在未完成发布且未携带匹配幂等键 | `409` |
| `CALIBRATION_SWITCH_FAILED` | 校准切换在指针提交前失败（已落 `FAILED` 尝试，可重试） | `409` |
| `CALIBRATION_RETRY_NOT_RECOVERABLE` | 重试时找不到可恢复的发布尝试 | `409` |

## 5. 置信度校准批次发布与可追溯契约（`calibration_batch_release`）

### 5.1 数据模型与持久化

- `CalibrationBatch`：`batch_id`、温度标量 `temperature`、生命周期 `status`（`DRAFT/READY/RELEASING/ACTIVE/SUPERSEDED/FAILED/INTERRUPTED/BLOCKED`）、整体 `overall_error_rate/ECE/NLL`、逐成分 `ComponentCalibrationStat(component, label_count, error_rate, ece, nll)`、`label_dependencies`（受治理标注 ID 列表）、`parent_batch_id`、`scope_policy` 与内容摘要 `digest = SHA-256(canonical_json(content_payload))`。
- `CalibrationLabel`：受治理标注，状态 `ACTIVE/WITHDRAWN`；批次—标注多对多链接表 `calibration_batch_labels`。
- `calibration_release_attempts`：每次发布一条 `ReleaseReceipt`（`release_id`、`idempotency_key` 唯一部分索引、`status`、`committed`、`previous_batch_id/current_batch_id`、`retry_count`）。
- `calibration_state` 单例行保存唯一有效指针 `current_batch_id` 与 `active_plan_id`；`calibration_scope_plans` 保存裁定计划；`calibration_report_archive` 保存每份报告的校准轨迹。全部位于既有 WAL SQLite（只读挂载时经 `resolve_writable_path` 回退）。

### 5.2 新旧批次适用范围裁定（系统裁定，非整批切换）

`adjudicate_scope(new, old, min_component_labels=20, improvement_tolerance=0.0)` 对成分并集逐成分裁决：

1. 新批不可用（`BLOCKED/RELEASING/...`）→ 沿用有效旧批，原因 `OLD_NEW_BATCH_UNUSABLE`。
2. 新批该成分 `label_count < min_component_labels`（少见成分标注太少）→ 沿用旧批，原因 `OLD_RARE_COMPONENT_INSUFFICIENT_LABELS`；表面低误差不得被当作已证实改善。
3. 样本充足但新批成分误差高于旧批 + 容差 → 沿用旧批，原因 `OLD_NEW_BATCH_NOT_BETTER`。
4. 样本充足且不劣于旧批 → 采用新批；严格更优记 `NEW_VERIFIED_IMPROVEMENT`，持平记 `NEW_VERIFIED_MATCHED`，无误差对比时记 `NEW_SUPPORTED_BY_LABEL_COUNT`。
5. 计划外成分统一回退当前有效批次（`DEFAULT_EFFECTIVE_BATCH`）。

裁定结果为确定性 `ScopeDecision`（`plan_hash` 覆盖完整计划），随发布提交持久化为活动计划；报告快照按句子所引证据的 `component` 取对应 `ScopeAssignment` 的温度计算逐句置信度，并在每个 `SentenceVerdict` 上落 `calibration_batch_id/calibration_temperature/calibration_batch_digest`。

### 5.3 标注撤回传播

`withdraw_label(label_id)` 将标注置 `WITHDRAWN`，把所有经链接或 `label_dependencies` 依赖它的批次置 `BLOCKED`（无论其处于 `ACTIVE/SUPERSEDED/READY`）。若当前有效指针批次被阻断，则沿 `parent_batch_id` 与最新可用批次选择替代者，重新生成单批裁定计划并原子移动指针；若被阻断的是旧范围批而当前新批仍可用，则保留指针，报告快照对命中阻断批次的成分施加 `FALLBACK_AFTER_DEPENDENCY_LABEL_WITHDRAWN` 覆盖并回退到有效批。任何新报告的路由结果都不得包含 `UNUSABLE` 状态批次。

### 5.4 中断、失败与恰好一次重试

发布在同一把服务锁内执行：持久化 `RELEASING` 尝试与批次状态 → （可选 `interrupt`/`simulate_failure`/`fault` 注入点）→ 裁定计划 → `commit_switch` 以 `BEGIN IMMEDIATE` + 指针前置条件做 CAS 提交 → 新批 `ACTIVE`、旧批 `SUPERSEDED`、尝试 `COMPLETED(committed=True, applied=True)`。

- 中断（进程在提交前消失）留下 `INTERRUPTED` 尝试，有效指针与活动计划不变；失败留下 `FAILED` 并把目标批回退 `READY`，同时抛出 `CALIBRATION_SWITCH_FAILED`（details 含 `release_id`）。
- `retry_release(release_id/batch_id/idempotency_key)` 恢复未完成尝试；提交由指针 CAS 与 `committed` 守卫，**切换只生效一次**。对已完成尝试的重复重试或相同 `idempotency_key` 重放返回 `applied=False, already_completed=True` 的同一回执，不重复移动指针、不重复写 `CALIBRATION_BATCH_RELEASED` 审计事件。
- 同批次存在未完成尝试且未提供匹配幂等键时，新 `release_batch` 抛 `CALIBRATION_RELEASE_CONFLICT` 并回带 `release_id`。

### 5.5 报告—留档同批一致性

`BloodBankRAGPipeline.ask` 在检索完成后、逐句核验前调用 `begin_report_snapshot(components, query_component)` 获取**不可变快照**（有效批次 id/温度/摘要 + 活动范围计划 + 成分选择），同一 `choice_for` 回调驱动全部句子的温度与批次标注；随后 `build_trace` 生成含 `scope_plan`、`applied_scope`、`withdrawal_overlays`、`sentence_calibrations`、批次清单与 `consistency`（授权批次集合、失配批次、`report_archive_batch_consistent`）的轨迹，经 `archive_report` 写入 `calibration_report_archive`，并以同一 dict 挂到 `compliance_report.calibration_trace`（及 `compliance_report.calibration`、顶层 `calibration_trace`/`calibration`）。审计 `COMPLIANCE_QUERY` 的 `detail` 携带 `calibration_batch`、`scope_plan` 与 `archive_id`。因此切换失败或仍在进行时，逐句置信度、报告轨迹与留档行必然对应同一（旧）有效批次集合。
