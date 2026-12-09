# ETTJ Self-Evolution 研究档案

这是 v0.1.0-research 研究原型，不是生产版本。项目用只读 SQL Agent 作为实验载体，研究在不更新模型权重的情况下，模型能否自主改进外部 Harness、继承有效变化并迁移到新任务。独立评估、数据隔离和安全边界由宿主持有。

| 阶段 | 实验报告 | 脱敏结构化指标 |
| --- | --- | --- |
| Stage 2：受控全量实验 | [结果](ettj-stage2-full-2026-12-09.md) | [JSON](ettj-stage2-full-2026-12-09.metrics.json) |
| Stage 2.1：自主调试与候选晋升 | [结果](ettj-stage21-2026-12-09.md) | [JSON](ettj-stage21-2026-12-09.metrics.json) |
| Stage 2.2：连续进化 | [结果](ettj-stage22.md) | [JSON](ettj-stage22.metrics.json) |
| Stage 2.2：OpenRouter 泛化与 Tool 补跑 | [结果](ettj-stage22-openrouter.md) | [JSON](ettj-stage22-openrouter.metrics.json) |
| Stage 2.3：Original / Compact / Minimal 小规模对照 | [结果](ettj-stage23.md) | [JSON](ettj-stage23.metrics.json) |

Stage 2.3 共 12 轮，三种架构均未提交候选。Minimal 使用较少进化 Token，但更早停在观察阶段，不能据此推断研发效率或质量提升。晋升门槛在该批验证题上不可达，即使满分也无法比 29/30 的基线提高 10 个百分点。各阶段的模型、提供方与测试口径以对应报告为准，不合并分数。

发布内容为代码、历史报告与聚合指标；原始模型轨迹、密钥、本地数据库和实际采购数据不在研究档案中。
