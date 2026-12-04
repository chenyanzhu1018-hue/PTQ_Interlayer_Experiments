# 实验一：基础量化算法复现

默认配置位于 `configs/qwen3_1_7b_wikitext2.yaml`：

- 模型：Qwen3-1.7B-Base
- 方法：FP16、RTN、GPTQ、GPTAQ、Qronos
- 位宽：W4A16、W3A16、W2A16
- Group size：128
- 校准：WikiText-2 train，32 × 512，seed 42
- 评价：WikiText-2 test PPL、量化时间、峰值显存、阶段时间

运行：

```bash
ptq-exp run --config configs/qwen3_1_7b_wikitext2.yaml
```

输出：

```text
results/experiment1/
├── fp16_fp16_r0.json
├── rtn_w4a16_r0.json
├── gptq_w4a16_r0.json
├── gptaq_w4a16_r0.json
├── qronos_w4a16_r0.json
├── ...
├── summary.csv
└── comparisons.json
```

`comparisons.json` 自动计算：

\[
G_{PPL}=\frac{PPL_{GPTQ}-PPL_{Qronos}}{PPL_{GPTQ}}\times100\%
\]

\[
R_{time}=\frac{T_{Qronos}-T_{GPTQ}}{T_{GPTQ}}\times100\%
\]

\[
R_{comp}=\frac{T_{extra\ compensation}}{T_{total}}\times100\%
\]
