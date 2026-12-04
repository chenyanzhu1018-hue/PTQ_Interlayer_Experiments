# PTQ Inter-layer Compensation Experiments

本项目是毕业设计的独立实验仓库。实验编排、PPL 评价、计时、结果汇总以及实验所需的
GPTQ、GPTAQ、Qronos 算法适配代码都在本仓库中。删除原始 `qronos` 文件夹后，
本项目仍可单独安装和运行。

## 项目边界

- 本项目负责：模型加载、量化、统一 PPL、分模块计时、实验矩阵和结果汇总。
- PyPI 安装的 Brevitas 只提供通用量化层和图变换基础设施。
- 本项目不读取、不导入也不修改本机其他 Qronos 目录。

## 快速开始

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"

ptq-exp run --config configs/qwen3_1_7b_wikitext2.yaml
```

Windows PowerShell 将 `source .venv/bin/activate` 替换为：

```powershell
.\.venv\Scripts\Activate.ps1
```

完整说明见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)、
[docs/EXPERIMENT1.md](docs/EXPERIMENT1.md) 和 [docs/BACKEND.md](docs/BACKEND.md)。
上游代码归属与许可证见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
