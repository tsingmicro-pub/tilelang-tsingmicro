# TsingMicro / TX81 Backend 实现调研报告

| 字段 | 内容 |
| --- | --- |
| 调研范围 | `tilelang/tsingmicro/`、`src/tsingmicro/`、`tilelang/jit/adapter/txda/`、相关测试与 `docs/compiler_internals/tsm_mlir_tx81_*.md` |
| 对照基准 | TileLang Backend 模型（`tilelang/backend/README.md`）、CUDA/Ascend 后端形态、内部 K 登记册（`tsm_mlir_tx81_progress.md`） |
| 调研日期 | 2026-11-06 |
| 闭环核验 | 2026-11-06（对照整改提交 `8c88850e`…`dbf48365`） |
| 结论摘要 | **审计行动项已基本闭环（11/11 代码向整改 PASS，文档/测试卫生 1 项 PARTIAL）**。初版指出的 P0 barrier 分叉、H2/H3、K50、T5、工具链与 `build_without_compile` 均已在主干落地；下文 §1–§7 保留初版问题陈述作历史对照，**以 §9 核验结果为准**。 |

---

## 1. 现状总览

### 1.1 编译与执行链路

```text
TileLang TIRX (tilelang.language / CUDA facade)
        │
        ▼
BackendContext  (target=ext_dev+keys=[tx81], execution=txda)
        │
        ▼
TX81PassPipelineBody     ← 仅 BindTarget + DEVICE_KERNEL_LAUNCH
        │
        ▼
device codegen (build_tx81)
  ├─ emit/emitter.py     TIRX → xta MLIR 文本
  └─ compile.py          tsm-opt → mlir-opt → clang → Xuantie link
        │
        ▼
xta → xta-spm-allocate → xta-to-tx81 → tx81-insert-barrier → tx81-to-llvm
        │
        ▼
RISC-V ELF + CRT(libvr.a) → Kuiper (txda) load/launch
```

### 1.2 包与方言所有权

| 层级 | 路径 | 职责 |
| --- | --- | --- |
| Backend 注册 | `tilelang/tsingmicro/{backend,target,pipeline,codegen,execution_backend}.py` | `BackendModule`、目标探测、设备 codegen、`txda` 兼容声明 |
| TIRX→xta | `tilelang/tsingmicro/emit/` | Python emitter + `TileBuilder` pybind |
| 接口方言 xta | `src/tsingmicro/dialect/` | 后端中立 memref 级 tile IR |
| 指令方言 tx81 + passes | `tilelang/tsingmicro/{include,lib}/` | 指令选择、SPM 分配、barrier、LLVM 降级 |
| CRT | `tilelang/tsingmicro/crt/` | `__Gemm` / `__Barrier` / DMA / CT 等 |
| 执行 | `tilelang/jit/adapter/txda/` + `runtime.py` | Kuiper 加载与启动 |

相对 CUDA/Ascend：**没有** `language/` / `op/` / `intrinsics/` Python 方言包；复用默认 `tilelang.language`（CUDA facade）。这与「TX81 用 xta 承接 tile 语义」的设计一致，但前端能力边界几乎全靠 emitter 的拒绝逻辑。

### 1.3 与标准 Backend 模型的符合度

| 要求 | 符合情况 |
| --- | --- |
| `register_backend(BackendModule)` | 符合 |
| 经 `lower.py` / `BackendContext` | 符合 |
| `PassPipeline` 承载完整降级顺序 | **不符合实质**：pipeline 是 stub，真降级在 codegen 子进程 |
| Host/Device codegen 分离 | 无 host codegen（`enable_host_codegen=False`），有意为之 |
| `build` vs `build_without_compile` | **契约虚假**：二者均调用 `build_tx81`，总是编 ELF |
| 一等 TVM target kind | 用 `ext_dev` + `tx81` key 模拟（TVM 无原生 kind） |

---

## 2. 软件架构审视

### 2.1 合理之处

1. **垂直切片清晰**：xta 作接口层、tx81 作指令层、CRT/Kuiper 作执行尾部，避免把 TX81 细节塞进共享 `tilelang/engine/`。
2. **刻意绕开 CUDA 式 TIRX 大 pipeline**：保留 `tl.tileop.*` 给 emitter，避免 layout/schedule 后难以还原 tile 决策——与 `tsm_mlir_tx81_backend.md` 目标一致。
3. **同步策略集中化方向正确**：channel-norm / gather-scatter 的 hand-placed barrier 已迁到 `--tx81-insert-barrier`，降低 lowering 与硬件 NCC 规则的耦合。
4. **能力契约有文档**：README、GEMM 约束、barrier 设计、progress K 表较完整，利于后续排障。

### 2.2 不合理设计 / 漂移

| 问题 | 说明 | 影响 |
| --- | --- | --- |
| A1. Pass 列表散落在多处 | 权威列表在 `codegen._device_passes()`；adapter 另有 `_PASSES`；部分测试手写子集 | 正确性分叉（见 §3 C1） |
| A2. 侧信道传 ELF | `_ARTIFACTS` 进程内 dict + `take_artifact`，非 IRModule 元数据 | 符号名不一致时静默重编；难调试 |
| A3. 双树方言所有权 | xta 在 `src/tsingmicro`，tx81 在 `tilelang/tsingmicro`；独立 CMake 工程 `TsingMicroMLIR` | 新人上手成本高；主构建与 standalone 行为易漂移 |
| A4. 无后端语言方言 | 不支持的 op 依赖 emitter 运行时拒绝，而非静态 dialect API | 用户/工具难发现能力边界 |
| A5. 进度文档过时 | Overall 表仍写 T6「Implementation is next」，但 barrier 已落地且 async 为默认 | 规划与代码不一致，误导排期 |
| A6. GEMM 布局规则双源 | C++ `GemmChannelLayout.h` 与 Python emitter 各自校验 extent/alignment | 规则漂移风险 |

### 2.3 建议方向（架构）

1. **单一真相源**：所有编译入口（codegen / adapter / cache / 测试 helper）只调用 `codegen._device_passes()`；禁止本地 `_PASSES` 副本。
2. **artifact 契约收紧**：`take_artifact` miss 应失败或强制使用完整 pass 列表；统一 `global_symbol` 与 adapter `kernel_name` 键。
3. **区分 emit-only / compile**：实现真正的 `build_without_compile`（只产出 xta），满足 deferred build / 缓存检查场景。
4. **文档对齐**：更新 `tsm_mlir_tx81_progress.md` Overall/T6 状态与 barrier_sync 文档中「默认 pipeline」描述。

---

## 3. 语义准确性与明显缺陷

严重度：Critical > High > Medium。下列 **C1** 为本次调研新确认、且与现有 K64 叠加的正确性洞。

### 3.1 Critical

#### C1. Adapter 回退路径省略 `--tx81-insert-barrier`

**证据**

```22:22:tilelang/jit/adapter/txda/adapter.py
_PASSES = ("--xta-spm-allocate", "--xta-to-tx81", "--tx81-to-llvm")
```

正式设备 pipeline：

```39:44:tilelang/tsingmicro/codegen.py
    return (
        "--xta-spm-allocate",
        "--xta-to-tx81",
        barrier,
        tx81_to_llvm,
    )
```

lowering 已假设 barrier 由 pass 插入（例如 channel-norm 与 GEMM 之间，见 `XtaToTx81.cpp` 注释）。当 `take_artifact(kernel_name)` 未命中时，adapter 用残缺 `_PASSES` 重编。

**触发条件示例**

- codegen 用 `global_symbol`（缺省时用 `global_var.name_hint`）作 `_ARTIFACTS` 键；
- adapter 用 `global_symbol` 缺省 `"kernel"`；
- 二者不一致 → miss → 无 barrier 重编。

**影响**：默认 async gather-scatter 下，channel-norm / memcpy / gather-scatter 可与后续 GEMM/WDMA 重叠 → **挂死或静默错误结果**（K64 类）。手写 barrier 已从这些路径移除，回退路径不再安全。

**修复建议**

1. 删除 `_PASSES`，统一调用 `_device_passes()`。
2. artifact miss 优先 fail-closed，或至少打明确警告。
3. 统一内核符号键（强制 `global_symbol`）。

### 3.2 High（语义 / ABI）

| ID | 问题 | 证据 / 状态 | 影响 |
| --- | --- | --- | --- |
| H1 | 整数 elementwise 经 f32（mode 0） | K10/K12 OPEN | `\|x\| > 2²⁴` 丢精度；融合树逐节点往返放大误差 |
| H2 | `xta.alloc` Global 仍用 DDR 占位基址 `0x1000000` | `XtaToTx81.cpp` `kDdrBase` | 非参数 global buffer 不是真实 host/workspace 指针；fill/copy 语义不完整 |
| H3 | InsertBarrier 未分析 `fp32_fp16` / `fp32_bf16` | `InsertBarrier.cpp` TypeSwitch 仅覆盖 Int8/Int32↔Fp32 | 窄化 convert 对 barrier 分析「不可见」；T4-C 路径依赖巧合顺序 |
| H4 | f32 GEMM 实际跑 TF32 | K57 | 非 IEEE f32；约 1e-2 量级误差若未声明易误判「算错」 |
| H5 | int8 engine transpose 硬件/固件错误 | K67/K68 | 编译器以 1-byte gatherscatter 绕过，语义正确但慢；勿再打开 `en_trans_*` |
| H6 | 标量参数 / 参数 ABI 不一致 | emitter 允许 `scalar_param`；lowering 要求 memref | 边界用例编译失败或行为不清 |
| H7 | `out_idx` / eager 输出未实现 | adapter `NotImplementedError`（K26） | 与其它后端 API 不一致，易踩坑 |

### 3.3 Medium（同步 / 覆盖）

| ID | 问题 | 说明 |
| --- | --- | --- |
| M1 | K65 | `__Memset` / `__CumsumPad` 内部异步序列是否需当 gap 仍未知 |
| M2 | K66 | CPU `llvm.load` 与引擎对不同 SPM 地址并发的文档/压测不足 |
| M3 | 测试路径也常省略 barrier | 大量 `_lower(..., xta-spm-allocate, xta-to-tx81)` 只做 IR 检查；设备路径依赖 JIT 正式 pipeline，但非 JIT helper 仍可能漏网 |
| M4 | 能力缺口被「拒绝」掩盖 | 中轴 broadcast、多轴 reduce、`clear=False` reduce、reverse cumsum、元素级 atomic 等（K14/K49/K46/K51/K53）——语义上明确不支持，但用户体验依赖报错质量 |

### 3.4 已修复对照（说明工程质量）

K63（256B bank-word 对齐）曾导致小 shape / 错位 scratch **静默算错**，已在 T4.5 修复；说明 TX81 路径历史上存在「过测试但硬件契约不足」类 bug，后续变更需坚持设备回归 + 对齐类 FileCheck。

---

## 4. 可维护性审视

### 4.1 规模与复杂度

| 组件 | 约行数 | 备注 |
| --- | --- | --- |
| `emitter.py` | ~725 | 前端识别与拒绝逻辑集中 |
| `XtaToTx81.cpp` | ~1515 | 最大单文件，指令选择主战场 |
| `Tx81ToLLVM.cpp` | ~708 | CRT 调用序列 |
| `InsertBarrier.cpp` | ~710 | 间隔分析 + 插入 |
| `XtaSpmAllocate.cpp` | ~517 | bump 分配 + scratch |
| `txda/adapter.py` | ~169 | 相对薄，但含危险回退 |

核心路径约 4k+ 行 C++/Python；CRT 另有大量 vendored C。整体对小团队可维护，但 **XtaToTx81 已接近「上帝文件」**。

### 4.2 主要可维护性风险

1. **Pass 列表复制**：已直接导致 C1；同类问题还会在测试 helper、文档示例中重复出现。
2. **文档与代码双轨**：progress Overall 表滞后（T6、async 默认）；barrier_sync 早期章节仍写「未进默认 pipeline」。
3. **工具链脆弱性**（`compile.py`）
   - 无 timeout：挂死的 `tsm-opt`/link 可永久阻塞；
   - Xuantie SDK 取 `sorted(...)[-1]`（字典序最大，不一定是正确版本）；
   - 强依赖 `LLVM_SYSPATH` / `TX8_DEPS_ROOT` 环境。
4. **进程内 MLIR 崩溃可打崩 Python**（K29）：计划 subprocess 隔离未完成。
5. **CRT WORKAROUND**（`common.c`）：为 `libkcorert.a` 补桩，掩盖链接契约问题。
6. **类型松散**（K40）：format 用 `I32Attr` 对 CRT `uint16_t`，能跑但易写错常量。
7. **缓存语义**（K33–K35）：mtime 戳、进程级 stamp、无淘汰——适合本机开发，不适合跨机共享缓存。

### 4.3 测试结构评价

- 覆盖面较好：dialect / emitter / opt FileCheck / elementwise / reduce / atomic / scan / gemm / barrier / jit / cache。
- 缺口：f16/bf16 sqrt/rsqrt 缺设备测（K42）；adapter 回退路径无负向测试；barrier 与 async 标志不一致时无「必须失败」断言。
- 建议增加：`test_adapter_fallback_uses_device_passes`、`test_artifact_key_matches_codegen`。

---

## 5. 性能优化审视

当前策略整体是 **正确性优先、性能 backlog**。主要代价点：

| 类别 | 问题 | 登记 | 优化方向 |
| --- | --- | --- | --- |
| SPM | 无 lifetime reuse，纯 bump 分配 | K25 / T5 Pending | 区间着色 / 活跃区间复用 temp 与 GEMM scratch |
| 融合表达式 | 每节点全形状临时；无满形状操作数时 zero-fill+add | K15/K16 | 临时复用；识别 broadcast 直接 VS 路径 |
| GEMM | 非对齐阶 channel 总是 channel_norm 拷贝 | K62 | 与 producer 融合；scratch 复用 |
| GEMM | 硬件融合 epilogue（bias/scale/relu）未用 | K59 | pattern 匹配后接 `enBias` 等 |
| GEMM int8 | 1-byte gatherscatter 物化 native layout | K67–K69 | 等厂商修 transpose / 文档化 TDMA；勿用坏路径 |
| Reduce | `reduce_mul` 仍走 scratch+gatherscatter | K50 | mul 已是紧凑输出，跳过 compact |
| Reduce | shared→fragment→shared 多余 memcpy | K47 | 直接 SPM reduce |
| Sync | 默认同 async + barrier；sync gather 全 worker drain 更贵 | K64 | 保持现状；禁止无 barrier 的 async |
| Atomic | 全区域 RDMA/WDMA + 跨 tile 互斥 | K54 | 正确性路径；需硬件原子指令才可优化 |
| Scan | 纯 CRT 软件路径 + 大 scratch | K52 | 硬件 scan 或更紧凑实现 |
| 编译 | 为缓存纯 tx81 层跑两次 tsm-opt | K41 | 可接受 (~20ms)；或单次跑切分输出 |

**性能优先级建议**

1. SPM lifetime（解锁更大融合 / 多 GEMM tile）——否则容量成为硬墙。
2. `reduce_mul` 去掉多余 gather（低成本、局部）。
3. GEMM 融合 epilogue（少一轮 CT）。
4. int8 transpose 快路径（依赖厂商）。

---

## 6. 问题优先级总表（初版行动清单，已归档）

> 下表为 2026-11-06 初版审计行动项。闭环状态见 **§9**；请勿再按「未修」理解本表。

| 优先级 | 项 | 类型 | 初版建议动作 | 闭环 |
| --- | --- | --- | --- | --- |
| P0 | C1 adapter `_PASSES` 缺 barrier | Bug | 统一 `device_passes()` | ✅ |
| P0 | async 标志与 barrier 选项一致性 | Bug | 单 helper 绑定 | ✅ |
| P1 | H3 InsertBarrier 覆盖 fp16/bf16 convert | Bug/语义 | 补 analyze | ✅ |
| P1 | H2 Global DDR 占位 | ABI | 拒绝 `alloc_global` | ✅ K70 |
| P1 | 测试/文档对齐正式 pipeline | 维护 | helper / progress / T6 | ⚠️ 部分 |
| P2 | SPM lifetime（K25） | 性能/容量 | 实现 T5 | ✅ T5.1+T5.2 |
| P2 | K50 reduce_mul | 正确性/性能 | 跳过 scratch/gather | ✅（实为正确性 bug） |
| P2 | H1 整数精度模式 | 语义 | 文档化危险范围 | ✅ 文档化（modes 1/2 仍 OPEN） |
| P3 | K59 融合 epilogue | 性能 | 曾建议接硬件 flags | ✅ 改判：禁止开启 |
| P3 | 工具链 timeout / SDK 选择 | 工程 | compile.py 硬化 | ✅（K29 进程隔离仍 OPEN） |
| P3 | 真 `build_without_compile` | 架构 | `emit_tx81` | ✅ |

---

## 7. 总结判断（初版，已由 §9 覆盖）

初版结论强调：adapter 缺 barrier 为 P0；PassPipeline stub 可接受但需单源 pass 列表；整数/TF32/DDR 需诚实拒绝或文档化；性能下一阶段应做 SPM 复用与廉价 lowering。

**复检后**：上述代码向问题已闭合；剩余主要是文档一致性与少数测试 helper 仍手写残缺 pass 列表（见 §9.2）。架构上 `PassPipeline` stub + 外部 MLIR 栈的形态未变，属有意设计。

---

## 8. 参考路径

- 架构计划：`docs/compiler_internals/tsm_mlir_tx81_backend.md`
- 进度与 K 表：`docs/compiler_internals/tsm_mlir_tx81_progress.md`
- Barrier：`docs/compiler_internals/tsm_mlir_tx81_barrier_sync.md`
- GEMM 约束：`docs/compiler_internals/tsm_mlir_tx81_gemm_constraints.md`
- 用户向说明：`tilelang/tsingmicro/README.md`
- TileLang Backend 模型：`tilelang/backend/README.md`

---

## 9. 整改闭环核验（2026-11-06）

对照提交：`8c88850e`（unify pipeline）→ `09864e62`（K50 + T5.1）→ `b6219f4b`（T5.2）→ `4ee8b96e`（toolchain + emit-only）→ `dbf48365`（K59 禁止）。
核验方式：源码与测试交叉核对；**未在本机重跑**宣称的 370/364 设备套件（以提交说明为准）。

### 9.1 逐项结果

| 优先级 | 项 | 结果 | 证据要点 |
| --- | --- | --- | --- |
| P0 | C1 adapter 回退缺 barrier | **PASS** | `_PASSES` 已删除；`ARTIFACT_KEY="kernel"`；`_compile_fallback()` 调 `device_passes()`；`test_adapter_fallback_uses_device_passes`。注：回退是**全量重编**，不是 emit-only（emit-only 属 P3） |
| P0 | async/barrier 选项一致性 | **PASS** | `device_passes(async_mode)` 单源生成两侧 flag + `assert`；`test_device_passes_*` |
| P1 | H3 fp32→f16/bf16 | **PASS** | `InsertBarrier.cpp` `analyzeNarrowConvert` + `Case<Fp32ToFp16Op, Fp32ToBf16Op>` |
| P1 | H2 global DDR 占位 | **PASS** | emitter 拒绝非参数 global alloc；K70；`test_emit_alloc_kernel_is_rejected` |
| P1 | 测试/文档对齐 | **PARTIAL** | T6 已标 Complete；barrier 文档写明默认经 `device_passes()`。但 progress T6 写「tests all call `device_passes()`」**过强**：`test_tsingmicro_emitter.py` 的 copy/fill **设备**路径仍手写三 pass且无 barrier |
| P2 | K50 reduce_mul | **PASS** | 直写 dst、不 reserve scratch；`test_reduce_mul_device`；登记为正确性修复（`leading>1` 旧路径读错） |
| P2 | H1 整数精度 | **PASS（文档）** | README 写明 `>2^24` / 融合节点往返；K10/K12 仍 OPEN（modes 1/2 未实现，符合「文档化」目标） |
| P2 | T5 SPM lifetime | **PASS** | T5.1 scratch arena + T5.2 liveness free-list；`test_lower_gemm_scratch_is_reused_across_ops`、`test_alloc_reuses_dead_buffers`、`test_emitter_reused_buffer_on_device` |
| P3 | 工具链 timeout / SDK | **PASS** | `_toolchain_timeout`（默认 120s）；`_sdk_version` 解析后 `max`；`TX81_XUANTIE_DIR`；对应 runtime 单测。K29 进程内 MLIR 崩溃隔离仍 OPEN |
| P3 | 真 `build_without_compile` | **PASS** | `build_without_compile=emit_tx81`；`test_emit_tx81_does_not_compile` 断言不写 `_ARTIFACTS` |
| P3 | K59 融合 epilogue | **PASS** | 探针证明不可用；文档「不得开启」；lowering 硬编码 fused flags=0；`dbf48365` |

### 9.2 残留缺口（不阻断闭环，建议跟进）

1. **设备测试 helper 卫生**：`test_emitter_copy_kernel_on_device` / `test_emitter_fill_kernel_on_device` 绕开 `device_passes()`。简单 copy/fill 当前可能碰巧安全，但与「单源 pipeline」策略冲突，且会让未来 gap op 回归漏测。建议改为 `passes=device_passes()`。
2. **progress.md 表述矛盾**：
   - 页眉仍写 `Last updated: 2026-11-04`，而 changelog 已有 2026-11-06；
   - T4 Overall / Next Steps 仍写「剩余 fused epilogue」性能项，与 K59「禁止开启」矛盾——应改为「已否决，勿启用」+ int8 transpose 快路径；
   - T6「tests all call `device_passes()`」应改为「生产入口必须；IR 检查可子集；设备 launch 应完整」。
3. **K48 描述**未注明 mul 例外（K50 已改）。
4. **`tsm_mlir_tx81_barrier_sync.md`** 一处仍称 `codegen.py` 的 `_PASSES`（函数已更名为 `device_passes`）。

### 9.3 核验结论

整改表中的代码向项**属实且已落地**；唯一需降级表述的是 P1「测试全部对齐」——生产路径（codegen / adapter / cache）已对齐，**部分设备测试仍手写残缺 pass**。H1 / K59 的完成形态与表意一致（文档化 / 禁止开启，而非实现 modes 或接硬件 flags）。

建议把 §9.2 的文档与测试卫生作为小 follow-up，不阻塞将本审计行动清单标为闭环。
