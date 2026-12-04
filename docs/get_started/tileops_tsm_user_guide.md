# TileOPs on TX81 用户手册

本手册面向需要在 TX81 上运行 TileOPs 算子的使用者与集成工程师。内容包括依赖清单、
从零安装步骤、第一个算子、使用约定、支持范围、验收方法与故障排查。

## 1. 这是什么

`tileops_tsm` 是 TileOPs 的 TX81 后端（target 名称 `tsm`）。使用者仍然调用 TileOPs 的
算子 API，例如 `tileops.norm.RMSNormFwdOp`；`tileops_tsm` 通过 TileOPs 公开的后端协议
接管这些调用，用 TX81 的 TileLang kernel 在 `txda` 设备上执行。

- TileOPs 源码不需要修改。
- 支持的算子在当前波次内（见第 7 节）；不支持的 dtype/形状/参数会给出明确原因。
- 算子实现是静态形状、按首次调用编译并缓存的。

## 2. 依赖清单

| 组件 | 要求 | 说明 |
| --- | --- | --- |
| 硬件 | 1 张 TX81 卡 | 每张卡 16 个 tile，每个 tile 3 MiB SPM；多卡用 `TXDA_VISIBLE_DEVICES` 选择 |
| 操作系统 | Linux x86_64 | 当前验证环境为 Linux 5.15 |
| Python | 3.10（当前 TX81 运行时） | TileOPs 官方声明 >=3.12；在 3.10 上 `tileops_tsm` 自动安装兼容 shim |
| torch | 与 `torch_txda` 匹配的版本（当前 2.11.0+cpu） | **不要**再安装官方 CUDA torch 覆盖它 |
| torch_txda | 厂商提供 | 注册 `txda` 设备；缺失时任何 `txda` 张量都无法创建 |
| TileLang | 本仓库构建（target `tx81`） | **不要**用 PyPI 的 `tilelang==0.1.12`：它没有 TX81 后端 |
| TileOPs | 源码 checkout（推荐） | Python 3.12 上也可以 `pip install -e` |
| TX81 工具链 | Xuantie GCC SDK、LLVM/MLIR、Kuiper runtime | 由 `TX8_DEPS_ROOT` / `LLVM_SYSPATH` 指向 |
| 构建产物 | `build/lib`、`build-tsm-opt/bin/tsm-opt`、`build-tsm-opt/crt/lib/libvr.a` | 缺一不可；详见第 3.3 节 |

`tileops_tsm` 自身没有额外的 pip 依赖，只使用 `torch`、TileLang 和 TileOPs。

## 3. 安装步骤

### 3.1 获取代码

```bash
git clone <tilelang-tsm-repo> tilelang-mlir-tsm
cd tilelang-mlir-tsm
git submodule update --init --recursive          # 3rdparty/tvm、3rdparty/cutlass

git clone <TileOPs-repo> ../TileOPs              # 也可以放在任意位置
```

`tileops_tsm` 默认在同级目录 `../TileOPs` 查找 TileOPs；放在别处时设置
`TILEOPS_ROOT`。

### 3.2 配置工具链环境

仓库根目录的 `tsm_env_setup.sh` 是环境模板：

```bash
source tsm_env_setup.sh
```

它导出以下变量（请按实际安装路径修改脚本）：

| 变量 | 作用 |
| --- | --- |
| `TX8_DEPS_ROOT` | TX81 头文件、静态库和 Xuantie GCC SDK 的根目录；编译 kernel 时必需 |
| `LLVM_SYSPATH` | LLVM/MLIR 安装根目录 |
| `LLVM_BINARY_DIR` | `mlir-opt` 等工具目录，通常为 `$LLVM_SYSPATH/bin` |
| `PYTHONPATH` | 追加 `$LLVM_SYSPATH/python_packages/mlir_core` |

验证：

```bash
test -d "$TX8_DEPS_ROOT" && echo "TX8_DEPS_ROOT ok"
test -x "$LLVM_BINARY_DIR/mlir-opt" && echo "mlir-opt ok"
```

依赖细节见 `docs/compiler_internals/tsm_mlir_tx81_dependencies.md`。

### 3.3 构建并安装 TileLang（本仓库）

推荐一次全量构建（主树 + `tsm-opt` + CRT）：

```bash
./build_tsm_mlir.sh
```

等价的 editable 安装方式：

```bash
pip install -r requirements-dev.txt
pip install -e . --no-build-isolation -v
```

快速 C++ 迭代（不安装，直接用源码和构建目录）：

```bash
cmake -S . -B build
cmake --build build -j"$(nproc)"
export PYTHONPATH="$(pwd):$PYTHONPATH"
```

运行 Python 时应看到：

```text
Loading tilelang libs from dev root: <repo>/build
```

这表示加载的是本仓库的开发构建，而不是 site-packages 里的其他 TileLang。

**修改 CRT 之后**（例如本仓库对 `reduce_mul` 的修复），必须重建 `vr` 目标：

```bash
cmake --build build-tsm-opt --target vr -j"$(nproc)"
```

设备测试链接的是 `build-tsm-opt/crt/lib/libvr.a`，只重建 `build/` 不够。

### 3.4 确认 torch_txda

`torch_txda` 由硬件厂商随 torch 提供。验证：

```bash
export TXDA_VISIBLE_DEVICES=24
python3 -c "import torch, torch_txda; torch.txda.set_device(0); print(torch.txda.get_device_name(0))"
```

`TXDA_VISIBLE_DEVICES` 的语义与 `CUDA_VISIBLE_DEVICES` 类似：进程内逻辑设备 0 对应
列出的第一张物理卡。

### 3.5 让 TileOPs 与 tileops_tsm 可导入

当前支持的方式是把本仓库加入 `PYTHONPATH`：

```bash
export TILEOPS_ROOT=/path/to/TileOPs        # 可选；默认 ../TileOPs
export PYTHONPATH="$(pwd):$PYTHONPATH"
```

无需 `pip install tileops`：`import tileops_tsm` 会把 TileOPs 的 `src/` 和仓库根加入
`sys.path`。在 Python 3.12 及以上也可以选择 `pip install -e ../TileOPs`。

### 3.6 安装验证

```bash
export TXDA_VISIBLE_DEVICES=24
python3 - <<'PY'
import torch, torch_txda
import tileops_tsm
tileops_tsm.register()
from tileops.norm import RMSNormFwdOp
print("tileops_tsm ready")
PY
```

能打印 `tileops_tsm ready` 即接入成功。

## 4. 第一个算子

完整可运行示例见 `examples/tileops_tsm/quickstart.py`：

```bash
source tsm_env_setup.sh
export TILEOPS_ROOT=/path/to/TileOPs
export PYTHONPATH="$(pwd):$PYTHONPATH"
export TXDA_VISIBLE_DEVICES=24
python3 examples/tileops_tsm/quickstart.py
```

核心代码：

```python
import torch
import torch_txda  # 先注册 txda 设备模块

import tileops_tsm  # 安装 3.10 shim、加入 TileOPs 路径

tileops_tsm.register()  # 每个进程调用一次

from tileops.norm import RMSNormFwdOp

torch.txda.set_device(0)  # TXDA_VISIBLE_DEVICES 选中的卡

x = torch.randn(256, 4096, dtype=torch.float16, device="txda")
w = torch.randn(4096, dtype=torch.float16, device="txda")

out = RMSNormFwdOp(normalized_shape=(4096,), eps=1e-6)(x, w)
torch.txda.synchronize()
```

要点：

- **先** `import torch_txda`，再创建 `device="txda"` 的张量。
- **先** `import tileops_tsm`，再导入 `tileops.<family>`。Python 3.10 上 TileOPs 的
  `manifest` 会导入 3.11 才有的 `importlib.resources.abc`；`tileops_tsm` 在导入时安装
  替身模块。顺序反了会看到 `ModuleNotFoundError: No module named 'importlib.resources.abc'`。
- **导入和注册是两件事**：
  - `import tileops_tsm` 只做导入准备（安装 shim、把 TileOPs 加入 `sys.path`），所以
    `from tileops.norm import RMSNormFwdOp` 能成功；
  - `tileops_tsm.register()` 才把 target `tsm`、设备信息和每个 op 的 builder 发布给
    TileOPs。缺少它时算子类仍能导入，但 `txda` 上的调用找不到 target，会退回内置
    CUDA kernel 并报
    `OpNotAvailableError: ... in-tree kernels do not run on txda:0; known targets for this op: []`。
- `register()` 每个进程一次即可（幂等），最晚要在**第一次算子调用之前**完成；放在
  family import 之前或之后都可以。
- 不传 `target=` 时按设备自动选择：`txda` 会被 `tsm` 认领。也可以显式写
  `RMSNormFwdOp(..., target="tsm")`，或调用 `tileops.set_default_target("tsm")`。

## 5. 使用约定

### 5.1 target 选择

| 方式 | 用法 |
| --- | --- |
| 设备自动检测（推荐） | 不传 `target=`，张量在 `txda` 上 |
| 显式指定 | `Op(..., target="tsm")` |
| 进程默认 | `import tileops; tileops.set_default_target("tsm")`（只影响之后绑定的 op 实例） |

同一个 op 实例在首次调用时绑定 target；不要用同一个实例在多种设备间来回调用，
换设备请新建实例。

### 5.2 可选输入与多输出

- RMSNorm/LayerNorm/GroupNorm 的 `weight`、`bias` 可以省略：`RMSNormFwdOp(...)(x)`。
- `FusedAddRMSNormFwdOp`、`FusedAddLayerNormFwdOp` 返回 `(output, residual_out)`。
- `VarMeanFwdOp` 返回 `(var, mean)`。
- `ReLU/ELU/SELU/LeakyReLU/Hardtanh/Hardsigmoid/Hardswish/Mish` 支持
  `inplace=True`：返回的就是传入的张量本身。

### 5.3 首次调用与缓存

kernel 按 `(算子, dtype, 形状, 构造参数)` 在首次调用时编译并缓存：

- 首次调用有编译延迟（通常每个 kernel 亚秒到数秒）。
- 进程内与磁盘缓存（`~/.tilelang/cache`）都会复用。
- 自定义缓存目录：`export TILELANG_CACHE_DIR=/path/to/cache`。
- 临时禁用缓存：`export TILELANG_DISABLE_CACHE=1`。
- 怀疑缓存过期或编译产物不一致时：`rm -rf ~/.tilelang/cache` 后重跑。

### 5.4 并发

一个进程只使用一张卡；多卡并行时给每个进程设置不同的 `TXDA_VISIBLE_DEVICES`
（例如 24/26/28），不要在同一张卡上同时跑两个测试进程。

## 6. 支持范围

当前波次支持的算子：

| 家族 | 算子 |
| --- | --- |
| elementwise | Add、Sub、Mul、Div、Maximum、Minimum、Pow（正数底）、Lerp、Clamp、Alibi；Abs、Neg、Sqrt、Rsqrt、Reciprocal、Exp、Expm1、Log、Log1p、Tanh、Sigmoid、SiLU、ReLU、LeakyReLU、ELU、SELU、Hardsigmoid、Hardswish、Hardtanh、Mish、Softplus、GELU（`tanh` 近似）、PReLU、SiLUAndMul、GELUAndMul（`tanh` 近似）、Sinusoidal、LogicalNot/And/Or（bool 输入）、Sin/Cos/Erf、Sign、Floor/Ceil/Trunc/Round、Isnan/Isinf/Isfinite（返回 bool）、NanToNum；比较 Eq/Ne/Lt/Le/Gt/Ge（返回 bool）、Where、MaskedFillScalar（后两者为真正的逐 lane select） |
| norm | RMSNorm、LayerNorm、GroupNorm、InstanceNorm（输入统计量）、FusedAddRMSNorm、FusedAddLayerNorm、AdaLayerNorm、AdaLayerNormZero、BatchNorm 前向（训练/推理）与反向 |
| softmax | Softmax、LogSoftmax、LogSumExp（末轴、其他轴、多轴、keepdim、dtype 覆盖、宽行流式） |
| reduction | Sum、Mean、Amax、Amin、Prod、Var、Std、VarMean、VectorNorm（ord=1/2/inf）、Cumsum、All、Any（bool 输入）、CountNonzero |
| gemm | GEMM（f16/bf16、四种转置、可选 bias）、BMM（f16/bf16） |
| quantization | INT8 量化（per-tensor/per-channel/per-token-group，与 torch 逐码一致）、INT8 反量化（per-tensor/per-channel/per-block，逐位一致） |
| rope | RoPE（neox / interleaved；1d / 2d 布局）、Llama-3.1 / YaRN / LongRoPE 缩放变体、按 positions 打包的 neox RoPE |
| mamba | SSDChunkCumsum、SSDStatePassing |
| attention | MergeAttentionStates |
| convolution | Conv1d/Conv2d/Conv3d（stride/padding/dilation/groups、可选 bias；im2col + 分块 GEMM） |
| pool | MaxPool1d/2d/3d、MaxPool1d/2d/3dIndices、AvgPool1d/2d/3d（kernel/stride/padding/dilation、ceil_mode、count_include_pad、divisor_override）；AdaptiveAvg/MaxPool2d（含 indices）；MeanPooling（均匀与 cu_seqlens 变长分块） |

dtype 以各 op 的 manifest 为准：多数 float 算子支持 f16/bf16/f32，FusedAdd 系列仅 f16/bf16。

**显式拒绝**（调用时抛出带 code 和原因的 `TsmUnsupported`）：

- 位运算、数值输入的 `all/any`、`count_nonzero`、`argmax/argmin` —— 需要布尔归约/
  索引通路；`argmax/argmin` 的 CRT 入口存在，但还没有携带下标的 reduce op。
- `nan_to_num` 的非默认 `posinf`/`neginf` 尚未覆盖（默认 dtype max/min 已支持）。
- `LogicalNot/And/Or`、`All/Any` 的**数值输入**（bool 输入已支持）：数值真值判断
  尚未接线（比较原语已可用）。
- `masked_fill` 的 0-dim 张量填充值 —— 运行期标量广播不可用（`MaskedFillScalar` 已支持）。
- 同时作用在末轴和非前导轴的广播：当非前导轴是 axis 0 时已支持（如
  `[8,1,1,512]` 广播到 `[8,16,512,512]`，内核用第三个 grid 轴固定该坐标）；
  作用在中间轴与末轴的形状仍拒绝（`broadcast.axes`）。
- `remainder/floor_divide` —— CT 除法器只有约 10 bit 尾数，商接近整数时 floor 可能取错方向
  （两者按精确比较验收）。
- 精确 GELU：`ErfFwdOp` 已支持，但 GELU 构建器仍只提供 `approximate="tanh"`。
- dropout —— 设备方言没有随机源。
- `cumprod` —— scan 引擎只做累加。
- 整数 dtype 的 elementwise/reduction —— f32 往返不能保证精确。
- PReLU 的 per-channel weight —— 中间轴广播尚未实现。
- FP8、W4A16/W4A8、GroupedGEMM、INT8 W8A8 GEMM —— 后续波次。
- attention/MoE/linear-attention/mamba/FFT/transform —— 后续波次。

支持与拒绝的机器可读来源是 `tileops_tsm/support.py`：

```bash
python3 -c "from tileops_tsm.support import to_json; print(to_json())"
```

## 7. 测试与验收

### 7.1 运行后端自带测试

```bash
./run_tsm_mlir_tests.sh --suite testing/tileops_tsm --timeout 2400
```

默认的 `./run_tsm_mlir_tests.sh`（project scope）会自动包含该套件。测试在缺少 TileOPs
checkout 或 TX81 设备时整体 skip，不会把环境缺失当失败。

### 7.2 用 TileOPs 官方测试验收

```bash
cd /path/to/TileOPs
python3 -m pytest -p tileops_tsm.pytest_plugin --tileops-target tsm --tileops-device txda \
    tests/ops/test_binary_arith.py -m smoke -q
```

- `-p tileops_tsm.pytest_plugin`：在 pytest 解析 `--tileops-target` 之前注册 target。
- 不支持的调用默认报告为"未验证 skip"；加 `--tsm-strict-refusals` 可把它们变成失败。

### 7.3 全量精度矩阵 runner

`tileops_tsm.runner` 按 manifest 的 workload 逐行运行算子，并套用 TileOPs 自己的
verification（容差、精确码等），输出 JSON 与 Markdown 报告：

```bash
# 全部已服务算子（按家族、按 op 可过滤）
python3 -m tileops_tsm.runner --json log/tileops_matrix.json --md log/tileops_report.md

# 只跑某几个家族 / 某个算子，或限制用例数做快速冒烟
python3 -m tileops_tsm.runner --family elementwise,norm
python3 -m tileops_tsm.runner --family gemm --op GEMMFwdOp --limit 4
python3 -m tileops_tsm.runner --list --family norm
```

报告里每一行的状态：

| 状态 | 含义 |
| --- | --- |
| `pass` | 通过该 workload 的 verification |
| `fail` | 运行成功但数值不满足 verification |
| `refused` | builder 显式拒绝，附 `code: reason` |
| `unvalidated` | reference 不适用于该调用，或没有可检查的输出 |
| `error` | 环境/构造/参考实现异常 |

已知参考侧限制：`torch_txda` 的 `F.batch_norm(training=True)` 把 running statistics 拷到
CPU 上做原地更新，返回值里的 device 张量因此保持原值。runner 检测到参考值未更新时，会用
参考自己的 batch mean 与 reciprocal standard deviation 按文档公式
`(1 - momentum) * old + momentum * batch` 重建期望值再比较；`tileops_tsm` 的写回同样由
`test_tileops_tsm_batchnorm.py` 单独验证。

命令在出现 `fail` 或 `error` 时返回非零。运行前建议 `rm -rf ~/.tilelang/cache`，
一次只用一个设备（`TXDA_VISIBLE_DEVICES`）。

### 7.4 自定义验收

在目标形状/dtype 上与 PyTorch 参考对比，建议容差：

| dtype | 场景 | rtol / atol |
| --- | --- | --- |
| f16 | 一般 elementwise/norm | 1e-3 / 1e-3 |
| bf16 | 一般 elementwise/norm | 1.6e-2 / 1.6e-2 |
| f32 | 一般 elementwise/norm | 1e-5 / 1e-5 |
| f16 | lerp | 5e-3 / 5e-3 |
| f16 | reduction | 1e-2 / 1e-2 |
| f32 | reduction | 1e-4 / 1e-4 |

## 8. 故障排查

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| `TX8_DEPS_ROOT is not set` | 未配置工具链 | `source tsm_env_setup.sh`，并按实际路径修改 |
| `LLVM_SYSPATH ... is not set` | 同上 | 同上 |
| `ModuleNotFoundError: No module named 'importlib.resources.abc'` | Python 3.10 上先导入了 `tileops.<family>` | 先 `import tileops_tsm`，再导入 TileOPs 家族模块 |
| `ModuleNotFoundError: No module named 'tileops'` | TileOPs 不在路径上 | 设置 `TILEOPS_ROOT`，或把 checkout 放到同级 `../TileOPs` |
| `device type ... 'txda'` 无法识别 / `torch has no attribute 'txda'` | 未导入 `torch_txda` | 在创建张量前 `import torch_txda` |
| `tsm cannot serve <Op> (<code>): <reason>` | 该 dtype/形状/参数不在支持范围 | 查看原因，按第 6 节调整，或等待后续波次 |
| `SPM allocation exceeds the per-core capacity` | 单 block 计划超过 3 MiB | 缩小形状或反馈具体 shape |
| `command failed: ... tsm-opt ...` | 构建缺失或过期 | 重新 `./build_tsm_mlir.sh`；检查 `TSM_OPT` 路径 |
| 修改 CRT 后行为未变 | 只重建了 `build/` | `cmake --build build-tsm-opt --target vr` |
| 行为与之前不一致、疑似旧 kernel | 缓存过期 | `rm -rf ~/.tilelang/cache` 或 `TILELANG_DISABLE_CACHE=1` |
| 首次调用很慢 | 正在编译 | 正常现象；后续调用走缓存 |
| 同一张卡上测试互相干扰 | 多进程共用一张卡 | 每个进程设置不同的 `TXDA_VISIBLE_DEVICES` |
| `EmitError: ... does not support ...` | kernel 用了后端尚未支持的构造 | 记录算子/形状并反馈 |

## 9. 生产化建议（可选）

当前 `tileops_tsm` 通过 `PYTHONPATH` 使用。要把它做成可安装的独立分发包：

1. 在仓库内为 `tileops_tsm` 增加自己的 `pyproject.toml`（包名建议 `tileops-tsm`，
   `requires-python = ">=3.10"`，依赖 `torch`；不要声明 PyPI 的 `tilelang` 依赖，
   因为它没有 TX81 后端）。
2. 声明 entry point，让 TileOPs 自动发现：

   ```toml
   [project.entry-points."tileops.backends"]
   tsm = "tileops_tsm"
   ```

3. 客户安装后仍需：
   - Python 3.10：先 `import tileops_tsm`（安装 shim）；entry point 在首次 op 调用时才
     加载，晚于 `tileops.<family>` 的导入。
   - Python 3.12+：`import tileops` 即可自动发现 target。
4. 固定版本：TileLang 提交、`TX8_DEPS_ROOT`、`libvr.a`、`torch_txda`。kernel 缓存 key
   已包含工具链与源码内容哈希，升级后旧缓存不会误用。
5. CI 中把 `./run_tsm_mlir_tests.sh --suite testing/tileops_tsm` 作为回归门禁。

## 10. 参考资料

- 设计与支持矩阵：`docs/compiler_internals/tileops_tsm.md`
- 支持/拒绝表：`tileops_tsm/support.py`
- 示例：`examples/tileops_tsm/quickstart.py`
- 工具链依赖：`docs/compiler_internals/tsm_mlir_tx81_dependencies.md`
- 后端架构：`docs/compiler_internals/tsm_mlir_tx81_backend.md`
