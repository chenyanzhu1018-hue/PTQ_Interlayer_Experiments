# 独立运行与代码来源

这个仓库含有实验所需的算法代码，不需要另一个本地源码仓库。服务器只需上传
`PTQ-Interlayer-Experiments`，然后安装本项目：

```bash
cd PTQ-Interlayer-Experiments
pip install -e ".[test]"
```

项目通过常规 Python 包依赖获得 PyTorch、Transformers、Datasets 和 Brevitas。
`src/ptq_interlayer/algorithms` 中保存实验直接使用的算法实现与适配；没有动态修改
`PYTHONPATH`，也没有指向其他本地工程的路径。

## 代码归属与修改边界

- `gpxq.py`、`gpfq.py`、`gptq.py`、`qronos.py` 以 AMD/Xilinx Brevitas
  Qronos 分支代码为基础，保留 BSD-3-Clause 文件头。
- `gptaq.py` 是为本实验整理的 GPTAQ 适配，文件中记录论文/实现来源。
- `profiling.py`、`engine.py`、配置、运行器与结果汇总代码是本实验工程新增内容。
- 通用量化层、代理量化器和图变换仍来自安装的 `brevitas` 包，不复制整个上游项目。

正式实验应记录本仓库 Git commit、Python 包锁定版本、GPU 和 CUDA 版本。结果 JSON
会同时保存运行参数，便于追溯。
