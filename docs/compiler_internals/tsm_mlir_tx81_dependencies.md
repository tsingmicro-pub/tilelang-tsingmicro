# TSM MLIR TX81 后端独立性与外部依赖分析

本文件记录 TX81 后端"能否独立工作"的扫描结论、外部依赖清单、发现的路径
硬编码风险，以及 2026-11-04 的修复与验证结果。

- 分析基线：`main` 分支 HEAD `fe4caa01`（含当时未提交的工作区改动）
- 分析范围：`tilelang/tsingmicro/`、`src/tsingmicro/`、`tilelang/jit/adapter/txda/`、
  `cmake/Tx81Crt.cmake`、`maint/scripts/build_tsm_mlir.sh`、顶层 CMake
- 结论日期：2026-11-04

## 结论

TX81 后端的代码链路是独立的：`TIRX -> xta -> tx81 -> LLVM -> RISC-V ELF ->
Kuiper`，全程不依赖 Triton、FlagTree 或 MagicKernel。`tilelang/tsingmicro/crt`
中仅剩 `triton_hybrid_value` 这一类型名残留，属于命名遗留，不是依赖。

但"独立"不等于"自包含"：

- 从源码构建需要外部 LLVM/MLIR 22 与 Xuantie GCC。
- 每次 JIT 编译都需要 `tsm-opt`、LLVM 22 的 `mlir-opt`/`mlir-translate`/
  `clang++`、Xuantie GCC、`tx81_deps` 静态库和自建 `libvr.a`。
- wheel 不携带上述工具链；原有代码还把本机路径写死为默认值。
- 功能上只覆盖 copy/fill/sync/elementwise 子集；GEMM、reduce、atomic、scan、
  gather 仍为 Pending。

## 编译链路

| 阶段 | 实现位置 | 产物 |
| --- | --- | --- |
| 后端注册 | `tilelang/tsingmicro/backend.py`（`ext_dev` + key `tx81`） | `BackendModule` |
| lowering | `tilelang/tsingmicro/pipeline.py` | 绑定 target、标记 device kernel |
| TIRX 到 xta | `tilelang/tsingmicro/emit/emitter.py` + native `TileBuilder` | `xta.mlir` |
| xta 到 tx81、tx81 到 LLVM | `tsm-opt`（仓库自建工具） | `tx81.mlir`、LLVM IR |
| 交叉编译 | `tilelang/tsingmicro/compile.py` | `kernel.so`（RISC-V ELF） |
| 加载执行 | `tilelang/tsingmicro/runtime.py`（ctypes 调 Kuiper） | kernel launch |
| 设备调用 | `tilelang/jit/adapter/txda/adapter.py` | torch 张量打包为 `void *args` |

## 外部依赖清单

### 构建期（从源码编译）

| 依赖 | 版本或约束 | 用途 | 配置入口 |
| --- | --- | --- | --- |
| LLVM/MLIR | 必须是 22.x；`build_tsm_mlir.sh` 用 `llvm-config --version` 断言 `22.*` | 编译 `tilelang_tsm_exchange`、`XtaDialect`、`tsm-opt`；tablegen | `LLVM_SYSPATH`、`MLIR_DIR`、`LLVM_DIR` |
| pybind11 | `>=2.12` | native Python 扩展 | `PYBIND11_DIR`，或 `python -m pybind11 --cmakedir` |
| CMake | `>=3.20`，打包要求 `>=3.26.1` | 构建 | - |
| Ninja | 任意 | 构建 | - |
| C/C++ 编译器、Python dev headers | C++17/20 | 构建 | - |
| ccache | 可选 | 加速重建 | - |
| `3rdparty/tvm` | submodule `TileLang/tvm`，绑定提交 `4211874e9` | TIRX、TVM runtime | `git submodule update --init` |
| `3rdparty/cutlass` | submodule | CUDA 用，TX81 不需要 | - |
| `TX8_DEPS_ROOT` | 外部 tar 树，不在仓库内 | TX81 头文件与静态库 | `-DTX8_DEPS_ROOT=` |
| Xuantie GCC SDK | `riscv64-unknown-elf-gcc` 10.4.0 | 交叉编译 CRT 为 `libvr.a` | 位于 `TX8_DEPS_ROOT` 子树中，自动探测包含该编译器的目录 |

`TX8_DEPS_ROOT` 中被引用的具体内容（`tilelang/tsingmicro/crt/CMakeLists.txt`）：

- `tx8-yoc-rt-thread-smp/interface/op_fw_sim_if/peripheral/include/`：外设头文件
- `rcs1fw-rtt/rcs1-intrisic/instr_rcs1/include/`：`instr_adapter.h`、`instr_def.h`、
  `instr_operator.h`、`instr_adapter_plat.h` 等
- `rcs1fw-rtt/rcs1-intrisic/common/include/`：`common_func.h`、`lib_log.h`
- `rcs1fw-rtt/rcsfw_include_interface.cmake`：引入 rtthread、bsp、libc_stub、csi
  等 include 与宏定义
- `rcs1fw-rtt/tool/rcsfw-xuantie-sdk/`：Xuantie GCC SDK

### JIT 编译期（每次生成 kernel ELF）

| 依赖 | 默认查找位置 | 随包分发 | 用途 |
| --- | --- | --- | --- |
| `tsm-opt` | `TSM_OPT`，或仓库内 `build-tsm-opt/bin` | 否（无 install 规则） | `--xta-spm-allocate --xta-to-tx81 --tx81-to-llvm` |
| `mlir-opt` | `$LLVM_SYSPATH/bin` | 否 | func/arith 转到 LLVM dialect |
| `mlir-translate` | `$LLVM_SYSPATH/bin` | 否 | LLVM dialect 转 LLVM IR |
| `clang++` | `$LLVM_SYSPATH/bin` | 否 | 编译 `--target=riscv64-unknown-elf` |
| `riscv64-unknown-elf-gcc` | Xuantie SDK | 否 | 链接 ELF |
| newlib、libgcc | 由 GCC multilib 解析 | 否 | `-lc`、`-lgcc` |
| `libvr.a` | `build-tsm-opt/crt/lib`、`build/tsingmicro/crt/lib`、`tilelang/lib` | 源码自建；install 规则会装到 `tilelang/lib` | TileLang vendored CRT（106 个 `.c`） |
| `libcommon_util.a` | `TX8_DEPS_ROOT/rcs1fw-rtt/lib` | 否 | 链接 |
| `libinstr_rcs1.a` | 同上 | 否 | TX81 指令 intrinsic |
| `liblibc_stub.a` | 同上 | 否 | libc stub |

### 设备执行期

| 依赖 | 说明 |
| --- | --- |
| Kuiper 运行时 `libhpgr.so` | 默认 `/usr/local/kuiper/lib/libhpgr.so`，可用 `KUIPER_LIB` 覆盖；通过 ctypes 调用 `txSetDevice`、`txModuleLoad`、`txModuleGetFunction`、`txLaunchKernel`、`txStreamSynchronize` |
| TX81 驱动与设备节点 | 由 Kuiper 安装提供；用 `TXDA_VISIBLE_DEVICES` 选择设备 |
| torch | 实测 `2.11.0+cpu`，CPU 版即可 |
| torch_txda | 实测 `0.1.0+20261014.3bd1dc0a`；注册 `torch.txda` backend，并依赖 `txops` |
| MLIR Python 包 | 不需要；`emit/` 只加载 native `tilelang_tsm_exchange`，全仓库 Python 无 `import mlir` |

### tilelang 基础 Python 依赖

`requirements.txt` 声明的运行时依赖：

- `numpy>=1.23.5`
- `apache-tvm-ffi>=0.1.11,<0.1.13`
- `torch`
- `cloudpickle`
- `ml-dtypes`
- `psutil`
- `tqdm`
- `typing-extensions`
- `z3-solver`

## 独立性评估

| 维度 | 结论 | 依据 |
| --- | --- | --- |
| 不依赖 Triton、FlagTree | 是 | 全路径无相关 import，CRT 中只有类型名残留 |
| 不依赖 CUDA、ROCm、Ascend、TVM-LLVM 后端 | 是 | 默认构建 `USE_CUDA=OFF`、`USE_ROCM=OFF`、`USE_ASCEND=OFF`、`USE_LLVM=OFF` |
| 不依赖 MLIR Python bindings | 是 | native module 静态链接 MLIR，`ldd` 只依赖 libstdc++、libm、libc |
| wheel 自包含 | 否 | 不含 `tsm-opt`、LLVM 工具、Xuantie GCC、`tx81_deps` 静态库 |
| 换机器开箱即用 | 修复前否，修复后需显式环境变量 | 见下文"写死路径问题与修复" |
| 功能完整度 | 子集 | T2 进行中；T3 到 T6 未完成；`out_idx` 未实现（K26） |

## 写死路径问题与修复

### 修复前

`tilelang/tsingmicro/compile.py` 在未设置环境变量时回落到本机路径：

- `LLVM_SYSPATH` 默认 `/login_home/chengwei/workspace/gerrit/llvm-22`
- `TX8_DEPS_ROOT` 默认 `/login_home/chengwei/workspace/gerrit/tx81_deps`

同时，链接参数手写了 multilib 路径：

- `riscv64-unknown-elf/lib/rv64imfdc/lp64d`
- `lib/gcc/riscv64-unknown-elf/10.4.0/rv64imfdc/lp64d`

本机 Xuantie SDK 实际只有 `rv64imafdc` 目录，上述路径不存在；此前能链接成功，
是因为 GCC 会用自带的 multilib 搜索路径兜底。换 SDK 版本时容易失败。

### 修复后

`compile.py` 不再内置任何本机默认路径：

| 环境变量 | 要求 | 行为 |
| --- | --- | --- |
| `LLVM_SYSPATH` | 必填 | 未设置或不是目录时报 `RuntimeError` |
| `TX8_DEPS_ROOT` | 必填 | 未设置或不是目录时报 `RuntimeError`；Xuantie GCC SDK 在其下自动探测 |
| `TSM_OPT` | 可选 | 显式指定二进制；未设置时使用仓库内 `build-tsm-opt/bin` |

报错示例：

```text
LLVM_SYSPATH is not set; export LLVM_SYSPATH to the LLVM/MLIR 22 installation
TX8_DEPS_ROOT is not set; export TX8_DEPS_ROOT to the TX81 deps tree
```

Xuantie multilib 改为由编译器自己解析：

- 执行 `gcc -march=rv64imfdc -mabi=lp64d -print-file-name=libc.a`（`libgcc.a` 同理）
- 取解析结果所在目录作为 `-L` 参数
- 解析失败时报错并提示检查 `TX8_DEPS_ROOT` 下的 SDK 安装
- `-march` 与 `-mabi` 提取为 `_TARGET_MARCH`、`_TARGET_MABI`，clang 与 gcc 共用

配套修改 `maint/scripts/run_tsm_mlir_tests.py`：

- 直接 `source tsm_env_setup.sh`，注入 `LLVM_SYSPATH`、`TX8_DEPS_ROOT`、
  `LLVM_BINARY_DIR`、`PYTHONPATH`；不再从 CMakeCache 推导路径
- 通过子进程环境把上述变量传给 pytest，保持一键测试可用
- `TSM_OPT` 未显式设置时仍使用仓库内 `build-tsm-opt/bin`

## TX81 CRT 约束

以下约束来自 TX81 指令/引擎语义或 CRT 实现，上层 lowering 必须显式适配。

### Reduce 输出对齐（C 维，16 字节）

- `__ReduceSum` / `__ReduceAvg` / `__ReduceMax` / `__ReduceMin` 只是把
  `src/dst/dim/shape/fmt` 原样转给 vendor 的 `RcsReduce` 引擎；CRT 不做
  stride 计算或补齐，也没有关闭补齐的接口。
- 引擎对最内轴（NHWC 的 C 维）归约时，**每个输出位置按 16 字节对齐写出**。
  f32 下实测输出 stride 为 4 个元素（参考 TXIR 分配
  `memref<1x1x4x4xf32>`），因此 `dst` 不能直接当作紧凑向量使用。
- 适配方式：`xta-spm-allocate` 为最内轴归约预留
  `leading * 16` 字节 scratch；`xta-to-tx81` 先归约到 scratch，再用
  `tx81.gatherscatter`（`src_stride_w = 16`、`dst_stride_w = elem_bytes`、
  `iter_w = leading`）压缩到真实目标。参考 Triton 后端采用相同做法。
- C 维对齐类别见 `tx81.c` 的 `get_cx_align_base_new(c, fmt)`：16/32 位格式为
  4/8/16/32/64，int8 最高到 128。
- f16/bf16 的输出 padding 与 f32 不同，尚未表征；当前 reduce 只接受 f32
  （`xta.reduce` verifier 会拒绝其他类型）。
- `__ReduceMul` 是 CRT 的软件实现（`op_reduce_mul_impl.c`，`one_align = 1`），
  输出紧凑，不需要 scratch/gatherscatter；当前统一路径会多做一次压缩，
  已记录为性能待改进项 `K50`。

### 其他

- core scalar SPM store 与 CT/DMA 队列不一致，且 CRT 未导出 cache-clean
  符号，因此标量回退路径不可用（见 K28）。
- `__GatherScatter` 的 SPM 地址范围由 `TX81_GS_SPM_ADDR_MIN/MAX` 限定；
  越界检查依赖传入的 `action`。

## 验证记录

| 验证项 | 结果 |
| --- | --- |
| 未设置 `LLVM_SYSPATH`、`TX8_DEPS_ROOT` | 两个变量均给出明确 `RuntimeError` |
| `TX8_DEPS_ROOT` 下的 V2.10.2 SDK | libc、libgcc 目录正确解析为 `.../V2.10.2/riscv64-unknown-elf/lib` 与 `.../lib/gcc/riscv64-unknown-elf/10.4.0` |
| 直接执行完整编译链路 | 0.12s 产出 293920 字节 RISC-V ELF，`file` 显示 `ELF 64-bit LSB shared object, UCB RISC-V, RVC, double-float ABI` |
| `test_tsingmicro_jit.py -k test_jit_copy_kernel`（关闭缓存，设备 26） | 1 passed |
| `test_tsingmicro_cache.py`、`test_tsingmicro_opt.py` | 3 passed，2 skipped |
| `test_emitter_t1.py`、`test_emitter_t2.py`、`test_dialect_t0.py` | 45 passed |
| `ruff check`、`ruff format --check` | 通过 |

## 最小独立部署集合

```text
tilelang wheel（当前 HEAD 重建，含 tilelang_tsm_exchange*.so 与 tilelang/lib/libvr.a）
tsm-opt                                         # 设置 TSM_OPT=
llvm-22/bin/{mlir-opt, mlir-translate, clang++}  # 设置 LLVM_SYSPATH=
Xuantie GCC SDK                                 # riscv64-unknown-elf-gcc、newlib、libgcc 10.4.0
TX8 deps 静态库                                 # libcommon_util.a、libinstr_rcs1.a、liblibc_stub.a
                                                # 设置 TX8_DEPS_ROOT=
Kuiper 运行时 libhpgr.so 与驱动                  # 设置 KUIPER_LIB=
torch、torch_txda、txops
TXDA_VISIBLE_DEVICES=<device>
```

## 后续事项

- `maint/scripts/build_tsm_mlir.sh` 仍保留 `LLVM_SYSPATH`、`TX8_DEPS_ROOT` 的
  本机默认 fallback（环境变量优先）。
- `tilelang/tsingmicro/README.md` 的 FileCheck 示例仍写成
  `${LLVM_SYSPATH:-/login_home/chengwei/workspace/gerrit/llvm-22}`。
- **wheel 分发缺口（2026-11-17 复核）**：
  - `libvr.a` **会**进安装产物：`tilelang/tsingmicro/crt/CMakeLists.txt` 有
    `install(TARGETS libvr ARCHIVE DESTINATION tilelang/lib)`，主构建在
    `TSM_USE_MLIR=ON` 时经 `src/tsingmicro/CMakeLists.txt` 引入它；
    `cmake --install` 实测落在 `<prefix>/tilelang/lib/libvr.a`，而
    `compile.py:_libvr_dir()` 的候选里就有 `<package_dir>/lib`，因此能找到。
  - `tsm-opt` **不会**进安装产物：`tilelang/tsingmicro/bin/CMakeLists.txt`
    只有 `add_mlir_tool(tsm-opt ...)`，没有任何 install 规则，主构建也不
    包含这个 `bin/` 子目录；`cmake --install` 的日志里 `tsm-opt` 出现 0 次。
    wheel 用户必须显式设置 `TSM_OPT`，`_tsm_opt()` 的两个候选路径在安装后都
    不成立。
  - 因此真正的剩余工作只有：把 `tsm-opt` 纳入安装产物（install 规则 + 让
    `_tsm_opt()` 查 `tilelang/bin/` 之类的安装位置），并把外部工具链探测做成
    统一的 manifest 或配置。
