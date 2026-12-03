# 守卫评测

[English](../docs/guardrail-limitations.md) · **简体中文**

正式发布的 Qwen 检查点在冻结的 Nemotron Safety 分片上评测了文本和图像安全判断。
两个分片均使用 `noul` 题型。 [原生评测报告](https://huggingface.co/ZeeoRe/jev-multimodal-qwen3.5-4b/blob/main/evaluation/native-v8.2.json)

<a name="what-was-measured"></a>

## 各模态准确率

| 分片 | 决策数 | 总体准确率 | 文本准确率 | 图像准确率 |
| --- | ---: | ---: | ---: | ---: |
| 验证集 | 5,743 | 87.52% | 92.71% | 77.59% |
| 测试集 | 5,469 | 85.54% | 92.61% | 71.26% |

评测线上守卫策略时，使用实际的判断规则和阈值。按服务支持的输入模态准备经复核的记录，分别统计召回率和假阳性率。

<a name="what-this-does-and-does-not-say"></a>

## 按指标的单位读分数

`prompt_injection.noul` 是概率。四档 `harm_severity.score` 是 0–3 档位索引的期望值。
有完整概率分布时，守卫使用上半档的概率之和。每个上半档对期望的贡献至少为其概率的两倍，
因此期望为 0.82 时，上半档的合计概率至多为 0.41。

用独立验证数据选应用阈值，对不确定或影响较大的请求在执行前复核。
[概率与置信度](questions-and-answers.md#reading-confidence) · [分阶段上线](staged-adoption.md)
