> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# blood_bank_rag — 血站采供血质控规程对话检索与权限失效引擎

面向血站冷链与成分血质控场景（RBC `2-6℃`、FFP `<= -18℃`、单采血小板 `20-24℃` 持续振荡、NAT/ELISA 双检隔离）的纯 Python 3.11 标准库合规检索与核验后端（无第三方依赖、支持离线纯 CPU 与只读挂载回退）。

## 核心能力与独立子包

1. `coldchain_query_core`：多轮冷链异常指代消解与 NFKC/全角/希腊字母/Emoji 精确字符及 UTF-8 字节偏移对齐。
2. `station_role_acl`：支持 `CollectionNurse`、`LabQC`、`ColdChainOps`、`TransfusionDirector` 四类岗位的检索前拒绝优先（Deny-Overrides-Allow）ACL 剪枝与策略哈希缓存。
3. `sop_revision_gate`：半开区间 `[effective_from, effective_to)` 时效门控、同族修订区间重叠冲突扫描与 `REVOKED`/`SUPERSEDED` 强制阻断。
4. `blood_bm25_dense`：在授权且有效条款子集上执行 BM25 + 64 维确定性语义向量 RRF/Z-Score/IPS 融合与稳定 LogSumExp 概率输出。
5. `clause_ground_checker`：温度缩放校准（降低 ECE）、自由能 OOD 拒识及逐句条款引用与数值阈值一致性核验。
6. `plasma_doc_registry`：SQLite WAL 乐观锁（`row_version`）持久化 SOP 与 ACL 变更，并自动失效下游三模块缓存。
7. `blood_rag_audit`：WAL 追加审计账本、缓存依赖 DAG 拓扑环检测与原子 JSON 清单导出。
8. `calibration_batch_release`：置信度校准批次发布与可追溯治理。批次携带温度标量、逐成分验证样本量/误差与标注依赖；系统按「少见成分样本下限 + 成分级误差不得回退」裁定新旧批次的**分成分适用范围**（主流成分换新、罕见成分沿用已验证旧批）；标注撤回自动阻断依赖批次并修复有效指针；发布状态机支持中断恢复，重试/幂等键保证切换**只生效一次**；每份报告在单次快照内完成逐句置信度路由，并将同一批次快照写入 `calibration_report_archive` 留档，切换失败或进行中报告与留档始终对应同一有效批次。

详细契约与陷阱定位见 [docs/SPEC.md](docs/SPEC.md)。

## 快速启动与验证

### 1. 运行全量单元测试（零第三方依赖）

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

### 2. 运行 CLI 正常演示与退化异常演示

```bash
PYTHONPATH=src python3 -m blood_bank_rag.cli demo
PYTHONPATH=src python3 -m blood_bank_rag.cli degraded
PYTHONPATH=src python3 -m blood_bank_rag.cli ask --role LabQC --query "第3袋RBC升温至＋８．５℃持续40分钟能否放行？"
```

### 3. 启动标准库 HTTP API 服务（或 Docker Compose）

```bash
PYTHONPATH=src python3 -m blood_bank_rag.server --host 0.0.0.0 --port 8000
# 或容器一键构建启动（默认映射宿主机 18619 -> 容器 8000）
docker compose up --build
```

主要接口：
- `GET /healthz`：健康状态与当前策略纪元哈希（含当前有效校准批次）
- `GET /routes`：全模块接口索引
- `POST /api/v1/blood/pipeline/ask`：端到端多轮质控合规核验报告（含 `calibration_trace` 与校准留档）
- `POST /api/v1/blood/query/resolve`、`POST /api/v1/blood/acl/evaluate`、`POST /api/v1/blood/sop/check-revision`
- `POST /api/v1/blood/retrieve/search`、`POST /api/v1/blood/ground/verify`
- `POST /api/v1/blood/registry/mutate`、`GET /api/v1/blood/audit/trail`
- 校准批次发布：`GET /api/v1/blood/calibration/summary|batches|labels|releases|scope|archive`、`POST /api/v1/blood/calibration/batches/register`、`POST /api/v1/blood/calibration/release`（支持 `interrupt`/`simulate_failure` 与 `idempotency_key`）、`POST /api/v1/blood/calibration/retry`、`POST /api/v1/blood/calibration/labels/withdraw`、`POST /api/v1/blood/calibration/scope`

校准批次 CLI 示例（新批 `CAL-NEW-2026Q4` 整体误差更低，但罕见成分 `Cryo` 仅 6 条标注，裁定结果为 RBC/FFP/Platelets/NAT_ELISA/WholeBlood 用新批、Cryo 沿用 `CAL-BASELINE-2026Q3`）：

```sh
PYTHONPATH=src python3 -m blood_bank_rag.cli calibration scope
PYTHONPATH=src python3 -m blood_bank_rag.cli calibration release --batch-id CAL-NEW-2026Q4
# 模拟发布中断后，用 retry 恢复；重复 retry / 相同幂等键重放不会二次生效
PYTHONPATH=src python3 -m blood_bank_rag.cli calibration release --batch-id CAL-NEW-2026Q4 --interrupt --idempotency-key rel-001
PYTHONPATH=src python3 -m blood_bank_rag.cli calibration retry --release-id REL-00001-xxxxxxxx
PYTHONPATH=src python3 -m blood_bank_rag.cli calibration withdraw --label-id CAL-LBL-Q4-CRYO-01 --reason "标注撤回"
PYTHONPATH=src python3 -m blood_bank_rag.cli calibration archive
```
