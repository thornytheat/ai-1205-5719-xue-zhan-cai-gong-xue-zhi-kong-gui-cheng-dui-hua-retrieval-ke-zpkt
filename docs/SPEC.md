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
