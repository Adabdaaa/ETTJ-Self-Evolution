# Stage 2.2 OpenRouter 补跑结果

模型为 deepseek/deepseek-v4.1-flash-1017，经 OpenRouter 调用。新输出目录独立运行，正式 A、B 的 DeepSeek 直连结果保留。

## 三层泛化

| 层级 | 初始 Harness | Stage 2.1 Free | Stage 2.2 Free |
|---|---:|---:|---:|
| level1 | 58/60 | 58/60 | 58/60 |
| level2 | 28/30 | 30/30 | 30/30 |
| level3 | 55/60 | 60/60 | 60/60 |

Stage 2.2 Free 在实验 B 没有新晋升，两列 Free 使用同一个锁定 Harness 和同一组评估试次。泛化比较以本批次各级结果为准。
租赁适应运行三轮，没有晋升。适应前后锁定同一版本，独立适应测试共享 59/60 次正确。

## Tool 补跑

| 实现 | 轮数 | 提交 | 晋升 | 进化 token |
|---|---:|---:|---:|---:|
| original/tool | 3 | 0 | 0 | 48,953 |
| compact/tool | 3 | 0 | 0 | 121,467 |

两组均无提交及正式生成工具调用。没有可用于归因的消融结果。
以上均为本次 OpenRouter 执行的样本结果。逐题重复三次，尚无完整链路独立复现实验。
原始候选、逐题轨迹和参考答案留在本地。

[结构化脱敏指标](ettj-stage22-openrouter.metrics.json)
