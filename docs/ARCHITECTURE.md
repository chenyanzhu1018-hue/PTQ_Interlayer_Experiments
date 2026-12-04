# 代码结构说明

```text
PTQ-Interlayer-Experiments/
├── configs/                     # 可复现实验配置
├── docs/                        # 研究设计和运行说明
├── src/ptq_interlayer/
│   ├── backend.py               # Brevitas/Qronos 后端边界与兼容性检查
│   ├── engine.py                # 模型加载、量化、评价和单次结果输出
│   ├── data.py                  # WikiText-2 固定长度样本构造
│   ├── evaluate.py              # 统一的 token-weighted PPL
│   ├── measurement.py           # CUDA 同步、阶段计时和 JSON 写入
│   ├── algorithms/              # GPTQ、GPTAQ、Qronos及公共 GPxQ 实现
│   ├── cli.py                   # 唯一命令行入口
│   ├── config.py                # 配置读取、验证、实验矩阵展开
│   ├── methods.py               # 算法注册和后端参数转换
│   ├── results.py               # CSV、比较指标和单位转换
│   └── runner.py                # 独立进程调度、断点续跑
└── tests/                       # 不依赖 GPU 的编排逻辑测试
```

## 分层原则

1. **研究层**只描述模型、数据、位宽、方法和指标，不依赖算法内部类名。
2. **适配层**将统一配置转换成本项目内部引擎的 CLI 参数。
3. **算法层**随项目保存，但与研究编排分目录，便于核对来源和许可证。
4. 每个方法/位宽使用新 Python 进程，避免模型状态及 CUDA 峰值相互污染。
5. 原始 JSON 是事实来源，CSV 和比较指标可随时重新生成。

## 为什么只复制实验所需算法

Brevitas还包含图像、语音、扩散模型、FPGA、FINN、ONNX 和训练量化功能。
本课题只需要其 LLM 权重量化路径。因此项目复制 GPTQ/Qronos 实验必需的算法文件，
通用量化组件通过 PyPI 依赖安装。这样既能在删除原始 Qronos 目录后运行，又不会把
图像、语音、FPGA、FINN 和 ONNX 示例混进毕业设计工程。
