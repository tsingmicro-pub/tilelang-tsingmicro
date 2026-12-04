# TX81 遗留问题清单（2026-11-17）

把 `tsm_mlir_tx81_progress.md` 的 K 表、各设计文档的"后续"章节，以及 2026-11-17
的复测结果整理成一份**可排期**的清单。K 表是历史登记（一行一个问题），本文按
"现在该做什么"重新分组，并给出实测依据。

Last updated: 2026-11-26.

## 1. 总览

功能主线（GEMM / elementwise / reduce / scan / atomic）已经跑通，剩余问题集中在
三层：

| 层 | 性质 | 能否自行推进 |
| --- | --- | --- |
| A. 硬件语义未定论 | 正确性依赖未文档化行为 | 不能，需要厂商答复（§2） |
| B. 前端/发射器表达能力 | 写不出某类 kernel | 能（§3） |
| C. 性能 backlog | 有实测收益的优化 | 能，按收益排序（§4） |
| D. 工程/文档卫生 | 低风险但持续消耗 | 能（§5） |

优先级建议：**A1（向厂商提问）→ C2/D 类收尾 → 其余**。动态 shape 主线（Phase 0–4b）、B1（`if`）与 B2（多 store / 元素级 atomic）均已完成；剩余动态 shape 项（动态流水线、stride 尾块）属性能/边角。
C1（G 分组）已于 2026-11-17 接入正式路径（§4 C1）；动态 shape 的
Phase 0–4a 已于 2026-11-26 完成（标量参数、符号 grid、动态外层维度、
`xta.loop`），见 `tsm_mlir_tx81_dynamic_shape.md`。B1 的**语句级**
`if` 也已于 2026-11-26 完成（常量折叠 + `scf.if`，见
`tsm_mlir_tx81_if_select.md` §5.2）；剩下的是 `T.Parallel` 内的元素级
条件，它先被 K22 的“单 store”规则挡住，正解是把它表达为 store 值上的
select，与元素级 atomic 同源，因此排在下一步。

## 2. A 类：硬件语义未定论

这些项的共性是**当前能过测试，但正确性依赖未文档化的硬件行为**，一旦规模或
形状变化就可能错值或挂死。

| 项 | 现象 | 影响面 | 需要的答复 |
| --- | --- | --- | --- |
| **K64** | `__GatherScatterAsync` 与后续 CRT 调用重叠时挂死；根因未知，Triton 同样复现 | 每步一条全排空 barrier 的唯一来源（`tsm_mlir_tx81_pipeline.md` §9.5b）；也是软件流水无收益的结构性原因 | 异步 gather-scatter 的完成判定与安全重叠窗口 |
| **K69** | `Nchw2nhwc` 与任意 CGRA 数据搬运 op 同 kernel 必现 `AP Kernel Run Timeout` | int8/布局变换快路径整条封死 | 完成判定、源布局契约、`shape2size` 未计 padding、TDMA timeout 触发条件 |
| **K67** | int8 `trans_src_b=true` 出错（Triton 复现） | int8 行主序 B / 转置只能走 1-byte gather-scatter（慢） | `SetQuant` 配置 |
| **K68** | `__Transpose` 4-D 形状语义未文档化 | 同上 | transform 形状定义 |
| **K65** | `__Memset` / `__CumsumPad` 内部异步链只在小形状验证过 | 大负载回归风险 | 是否与 K64 同源 |
| **K66** | CPU 与 CT/NE 访问**不重叠** SPM 地址的并发只做了 5/5 小规模 probe | barrier 规则能否放宽 | 是否保证并发安全 |
| **K28** | scalar SPM store 与 CT/DMA 不 coherent，且无 cache-clean 符号 | 堵死整数精确模式（K10/K11/K12）、元素级 atomic、`return_prev` | 是否提供 coherent scalar 路径 |

`tsm_mlir_tx81_barrier_sync.md` §6 已有 10 条逐项问题，可直接作为给厂商的清单；
本文不重复列表，只标注它们各自卡住了哪条上层能力。

## 3. B 类：前端 / 发射器表达能力

以下均已用最小 kernel 复测确认仍然被拒绝（2026-11-17，宿主侧 emit）：

| 缺口 | 复测结果 | 卡住什么 |
| --- | --- | --- |
| **`if` 分支** | **已支持**（2026-11-26）：语句级（常量折叠 + `scf.if`）与 `T.Parallel` 内元素级条件（select 化 store + 索引 ramp） | causal mask、整块与逐 lane 条件写入；仍缺的是两个不同目标 buffer 的元素级 if/else（多 store，K22）与元素级 atomic |
| **一个 `T.Parallel` 只能一个 `BufferStore`** | **已支持**（2026-11-26）：多 store 按源码顺序各发一次 elementwise pass；元素级 `T.atomic_add/max/min` 在 nest 覆盖整个目标 buffer 时复用 tile atomic | 部分目标区域的元素级 atomic 与“两个目标 buffer 的 if/else”仍被拒 |
| **符号/动态 shape** | **已支持**外层动态轴、符号 grid、运行期循环、动态 extent 作为值、运行期 count 的部分尾块与 varlen 段边界（Phase 2–4b） | 动态流水线、stride 化尾块、引擎写段表时的 drain 仍缺 |
| **`reduce(..., clear=False)`** | `EmitError: T3 emitter supports clear=True reductions only` | 跨调用累加（K46） |
| **`T.Persistent`** | 不可用（见上） | 持久化 kernel / wave 调度 |
| select 类表达式 | `T.if_then_else(...)` 在融合树中不支持（K44） | 元素级 select |
| DDR↔DDR copy / >64 KiB global fill / 双 global partial region | 拒绝（K23/K24/K19） | 纯 DDR 搬运算子 |
| GEMM 操作数必须是整块 SPM buffer | 拒绝（K61） | 直接消费 DDR 操作数 |
| 无 workspace allocator | 非参数 global buffer 直接报错（K70） | 中间结果落 DDR |
| 非连续广播的 unary / 两个非连续操作数 | 拒绝（K71 余项） | 复杂布局 elementwise |

**B1（`if` 分支）** 与 **B2（多 store / 元素级 atomic）** 均已完成。剩余的小缺口
（两个目标 buffer 的元素级 if/else、部分目标区域的 atomic）都依赖谓词或地址偏移，
排序低于 Phase 4b 的 varlen 与 buffer-extent 上界。

TileOPs 算子的逐 op 支持任务列表见
[`tileops_tsm_tasklist.md`](tileops_tsm_tasklist.md)（`tileops_tsm` 是 TileOPs 的 TX81
特化实现）。当前 attention 主线已服务 GQADense/WithLSE 的单 query-block 切片，
MoE 全家族仍待运行期索引 gather/scatter 与带 index 的归约。

动态 shape（B 类里未单列的一整块）的现状与分阶段计划见
[`tsm_mlir_tx81_dynamic_shape.md`](tsm_mlir_tx81_dynamic_shape.md)。2026-11-26 起
Phase 0–3 与 Phase 4a 已实施：标量参数 ABI、由输入张量形状求值的符号 grid、
global buffer 的动态外层轴、带运行期上界的串行循环（`xta.loop`）、以及把动态
extent 作为尾部标量参数传入设备、运行期 count 的部分尾块（`TX.copy_1d`）与
varlen 段边界（`xta.load_scalar`）都已可用（同一编译产物跑多个尺寸）。

2026-11-23 的实测边界、硬件侧可用原语与分阶段方案见
[`tsm_mlir_tx81_if_select.md`](tsm_mlir_tx81_if_select.md)：发射器当前只在
`_ELEMENTWISE_OPS`/`_UNARY_CALLS` 内识别表达式，比较与 select 均被拒绝；而
CRT 的 `relation.c`、`logic.c`、`argmax.c` 已经提供对应原语，缺口在编译器表面。

## 4. C 类：性能 backlog（按实测收益排序）

### C1. G 分组（K87 原型 → 正式路径）——已接入，2026-11-17

**收益**：2048³ f16 `256×512×512`，G=1 0.995 ms → G=2 0.795 ms（**−20%**）；
4096³ 6.93 → 5.46 ms（**−21%**）。分组把 B tile 在 SPM 里跨 G 个 M tile 复用，
把 B 的 DDR 流量除以 G。

**当时（同日早些时候）的两个阻塞点，已解决**：

1. `select_gemm_config` 的 `group=2` 分支不可达：
   `blocks(512,512,G=1) == blocks(256,512,G=2)` 恒等，前面那条
   `if blocks(512) >= MIN_BLOCKS` 总先命中。枚举 m∈[64,16384]×
   n∈{512,1024,2048,4096} 命中数为 **0**。
2. `GemmConfig.group` 没有消费者：生产代码里没有 kernel builder。

**现在的形态**：

- 新增 `tilelang.tsingmicro.build_gemm_kernel(M, N, K, config, dtype)`，把
  `GemmConfig`（含 `group`）变成真正的 `PrimFunc`；分组就是 G 个 A staging +
  G 个累加器 + 每 K 步 G 个 GEMM，共用一份 B。它对不整除的 shape 直接报错，
  因为 kernel 每个 copy 都搬整块、没有边界谓词（本后端不支持 `if`）。
- `select_gemm_config` 的分组条件是**未分组 256-tile 的网格超过一个 wave
  （>16 blocks）且 `M % 512 == 0`**。一个 wave 以内网格会塌陷，G=1 更快
  （2048×1024×2048：0.5733 vs 0.6060 ms）。
- 分组分支返回 `prepack_b=False`：256-tile 尺寸下预打包中性或略负
  （2048³：0.8413 plain vs 0.8400 packed），省掉调用方一次 DDR 往返。

**实测**（f16，设备 31，`build_gemm_kernel` + `tilelang.compile`）：

| shape | 选型 | ms | 对照 |
| --- | --- | --- | --- |
| 1536x2048x2048 | (256,512,512) G=2 | 0.6823 | G=1 0.8538 |
| 2048x2048x2048 | (512,512,512) G=1 | 0.83 | G=2 0.79~0.84（同量级） |
| 1024x4096x2048 | (512,512,512) G=1 | 0.8403 | G=2 0.8157 |
| 1024x2048x2048 | (256,512,512) G=1 | 0.5870 | G=2 0.5863（持平） |
| 2048x1024x2048 | (256,512,512) G=1 | 0.5733 | G=2 0.6060 |

**G 的 SPM 边界**（`dev_dbg/pipeline/probe_group_compile.py`，2048³ f16）：

| tile | G=1 | G=2 | G=3 |
| --- | --- | --- | --- |
| (256,512,512) | ok（5 barrier） | ok（10 barrier） | SPM 超限 |
| (512,512,512) | 仅预打包 B 时 ok | 超限 | 超限 |

即 G=2 只适用于 `256×512×512`，且 G=3 在本轮 K88 之后仍不可行。G≥3 若要可行，
需要「累加器只占一份 SPM」之外的进一步腾挪（见 `blocked_prepack.md` §7quinquies
的 G=3 分析）。

**遗留**：2048³ / 4096³ 上 G=2 与 512-tile 同量级（0.79~0.84 vs 0.82~0.83），
本轮保守地保留 512-tile 作为首选；若要彻底定案，需要在多台设备上重复
best-vs-best（本轮只有设备 31 的数据）。

### C2. 预打包 API 收敛（`tl.tx81_prepacked_b`）

- `PassConfigKey` 里**没有**这个 key，`PassContext(config={"tl.tx81_prepacked_b": 1})`
  实测直接报 `Invalid config option`；`kernels/prepack.py` 的 docstring 却写着可用，
  与 `tsm_mlir_tx81_blocked_prepack.md` §6 的说明矛盾。
- 现状只能靠 `TSM_PREPACKED_PARAMS` 环境变量。
- 修法：在 `tilelang/transform/pass_config.py` 注册一个 key（一行），或让
  `codegen._prepacked_params` 只读函数属性。

### C3. A（activation）预打包

只有 f32 4096³ 净赚（+1.56 ms），f16/bf16 全负（`tsm_mlir_tx81_gemm_perf.md`
§8.5d）。真正划算的方向是**让产生 A 的 kernel 直接输出 blocked**，属于图级
融合，暂不在设计范围。

### C4. 其余

| 项 | 现状 | 备注 |
| --- | --- | --- |
| `num_stages` 流水 | 已实现多槽轮转，无收益 | 等 K64 或 GEMM/DMA 时间比翻转（`tsm_mlir_tx81_pipeline.md` §9） |
| 硬件融合 epilogue | 不可用（K59） | bias/scale/relu 多一轮 CT |
| SPM 二次紧凑化 | 目标形状 slack = 0 | P1–P3 已暂停 |
| cumsum / atomic | 纯软件路径、全序列化（K52/K54） | 需硬件原语 |
| int8 转置快路径 | 依赖厂商（K67–K69） | 见 §2 |
| `reduce_mul` 的 gather | 已直写 dst（K50） | 无剩余 |

## 5. D 类：工程与文档卫生

| # | 项 | 具体 |
| --- | --- | --- |
| **D1** | 文档过期陈述 | `progress.md` 头部 `Last updated` 落后于 changelog；K 表 Open 分区里有 5 行正文写着 "Fixed:"（K26/K50/K71/K73/K74）；`gemm_perf.md` 的 `num_stages` 说明停在 K86 前；`pipeline.md` §5ter.5 的"2 槽超限"停在 K88 前 |
| **D2** | 测试 helper 绕开 `device_passes()` | `test_tsingmicro_emitter.py` 的 `test_emitter_copy_kernel_on_device` / `test_emitter_fill_kernel_on_device` 手写三条 pass 且**不含 barrier pass**（audit §9.2 第 1 条至今未修） |
| **D3** | wheel 分发缺口 | `libvr.a` **会**装进 `tilelang/lib/`（已验证 `cmake --install`），但 `tsm-opt` 没有任何 install 规则（`tilelang/tsingmicro/bin/CMakeLists.txt` 只有 `add_mlir_tool`，且主构建的 `src/tsingmicro` 不 add `bin/`），所以 wheel 用户必须自设 `TSM_OPT` |
| **D4** | K42 | f16/bf16 `sqrt`/`rsqrt` 只有 lowering 覆盖，没有设备用例 |
| **D5** | 缓存 | toolchain stamp 用 size/mtime（K33）、进程内只算一次（K34）、不淘汰旧条目（K35）、首次命中仍付 ~1.3 s 初始化（K36） |
| **D6** | 崩溃隔离 | `TILELANG_TSM_ISOLATE=1` 才开子进程 emit，默认关闭（K29） |
| **D7** | `prepack` docstring 与实现不符 | 见 C2（本轮已把 `kernels/prepack.py` 的说明改成环境变量/`TSM_PREPACKED_PARAMS`） |

## 6. 本轮（2026-11-17）新增的复测结论

- `(256,512,512)` 的 **G=2 在 K88 之后可编译**，G=3 仍超 SPM（C1）。
- **预打包 B + 分组可以共存**，但同一进程内先编译 plain、后在
  `TSM_PREPACKED_PARAMS=1` 下再编译时，`JITImpl._kernel_cache` 的键
  （`parse_cache_key`）不含该环境变量，会**复用旧 kernel 而静默算错**
  （实测 `max_err=759`）。分组选型因此返回 `prepack_b=False`；若将来要让
  同一个 JIT 函数两种模式共存，必须先把 prepack 变成编译参数（C2）。
- `select_gemm_config` 的 `group=2` 分支原来不可达，已用穷举证明，并按
  实测定成"超过一个 wave 且 M 整除"的条件（C1）。
- 不分块的 shape **不能**交给分块 kernel：`520³` + 128-tile 在设备上返回
  `inf`（copy 越过边界读）。`build_gemm_kernel` 因此对不整除的 shape 报错。

## 7. 参考

- [`tsm_mlir_tx81_progress.md`](tsm_mlir_tx81_progress.md)——K 表（历史登记）
- [`tsm_mlir_tx81_pipeline.md`](tsm_mlir_tx81_pipeline.md)——流水线现状与 NCC/barrier 分析
- [`tsm_mlir_tx81_barrier_sync.md`](tsm_mlir_tx81_barrier_sync.md) §6——给厂商的问题清单
- [`tsm_mlir_tx81_gemm_perf.md`](tsm_mlir_tx81_gemm_perf.md)——GEMM 性能与预打包成本模型
- [`tsm_mlir_tx81_blocked_prepack.md`](tsm_mlir_tx81_blocked_prepack.md)——blocked 预打包设计
- 探针：`dev_dbg/pipeline/probe_group_m.py`、`probe_group_compile.py`、
  `probe_group_table.py`、`probe_pipeline_eligibility.py`
