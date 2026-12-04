# TX81 barrier 同步调研与统一插入 pass 设计

本文是 T6.1 的调研产物：先依据 TX81 文档与 Triton 参考实现，明确
`tx81.barrier` 的语义、代价与插入原则，再给出 TileLang 侧统一
barrier 插入 pass 的设计方案。本文只做调研与设计，不包含实现。

## 1. 背景与目标

- `tx81.barrier` 在 `tx81-to-llvm` 中 lower 为 `__Barrier`，CRT 实现是
  `RcsWaitfinish()`（`tilelang/tsingmicro/crt/lib/Tx81/barrier.c`）：等待
  本 worker 所有已下发的命令完成，即**排空该 worker 的 CT/NE/RDMA/WDMA/
  TDMA/SCALAR 队列**。
- 每插入一个 barrier 就多一个同步点，直接损失引擎间与队列间的重叠；
  gather-scatter 的同步入口（`__GatherScatter` 末尾的 `RcsWaitfinish()`）
  性能代价大也是同一原因。
- 现有 barrier 由 lowering 各分支手工插入（见 §4），彼此独立、缺乏统一
  依据，容易漏插或重复。目标是由一个统一 pass，依据内存依赖与已知硬件
  缺口决定插入位置。
- barrier 的**主要目的**：同步 RISC-V CPU（KCORE）与 NE/CT 对同一地址的
  并发访问；同 worker 内 SPM 上的跨引擎访问主要由 NCC 依赖检测保证
  （§2），只有检测覆盖不到或已知失效的地方才需要软件 barrier。

## 2. 硬件同步模型（文档依据）

### 2.1 NCC 队列与调度

《TX81芯片用户手册 V1.0》§6.1.1.5（NCC 特点）与
`doc/TX81/tx81-kcore-ncc-instruction-flow.html`：

- 每个 tile 内部有一个 RISC-V C908（2-hart SMP），跑一份独立的 kcore 固件
  实例，拥有自己的 SPM、ringbuffer 与 NCC；**tile 与 worker 是 1:1**。
  详见 [`tsm_mlir_tx81_worker_tile_model.md`](tsm_mlir_tx81_worker_tile_model.md)。
- 指令的 bits 8-9（`I_WORKER0/1/2`）选择的是 **tile 内部的寄存器窗口**
  （`NCC_ADDR + (workerid % 3) << 20`），不是选择 tile；三个编译器都恒填 0。
- 每个 worker 6 条 cmd queue（CT / NE / RDMA / WDMA / TDMA / SCALAR），
  NE/CT/RDMA/WDMA 深 6，TDMA/SCALAR 深 4。
- **queue 内顺序发射；queue 间 round robin；只有 head 且"依赖解除"的
  指令参与调度；worker 之间默认没有依赖关系。**
- 依赖检测：**SPM 按 48 个逻辑 bank**、**DMA 按地址 overlap 存 16 条
  历史**。
- Worker 默认并行模式；串行模式（worker 内强依赖）由 KCORE 配置，
  现固件中从未启用（Triton 侧源码确认，见
  `triton_tx81_v3.6/docs/backend/tsingmicro-ncc-dispatch-model.md` §5）。

### 2.2 保序的边界

| 场景 | 是否由硬件保证 | 依据 |
| --- | --- | --- |
| 同 worker、同 SPM 区间，跨 queue（如 CT→WDMA、NE→CT） | 是（依赖检测，粒度较粗） | 手册 §6.1.1.5 |
| 跨 worker / 跨 Tile | 否，需要 mailbox / 状态轮询 | "worker 之间默认没有依赖关系" |
| DMA 地址历史超过 16 条 | 不保证，编译器不应依赖超深度发射 | 手册 §6.1.1.5 |
| gather/scatter 异步入口后接其他 CRT 调用 | **已知失效（会 hang）** | Triton 实测，K64 |
| SCORE/DTE、跨 Tile Stream | 不归 NCC 管 | 本地 HTML 保序分析 |

- SPM 结构：8 bank × 2048 bit（=256 B），LSB interleaving，端口一拍一个
  地址/一拍 2048 bit 数据（手册 §6.1.1.9）。这也是 GEMM 256 B 对齐约束的
  来源（见 `tsm_mlir_tx81_gemm_constraints.md` §3.1）。
- 48 逻辑 bank 的粒度约为 3 MB / 48 ≈ 64 KB，**不 overlap 的区间也可能
  被串行化**：只会损失性能，不会错。

### 2.3 gather-scatter 的特殊性

- 同步入口 `__GatherScatter` 末尾有 `RcsWaitfinish()`；异步入口
  `__GatherScatterAsync` 只少了这一行。
- Triton 实测：异步入口在部分形状下会与后续 CRT 调用重叠并 hang；每条
  gather/scatter 后立即同步则稳定通过；只在下游某一类指令前同步不足
  （见 `triton_tx81_v3.6/docs/backend/tsingmicro-async-gatherscatter-ncc.md`）。
- 根因未确认（NCC 跨 queue 依赖检测的覆盖范围与窗口未知），因此当前把
  "每次 gather-scatter 后同步"当作安全基线；这一条是**已知硬件缺口**，
  不属于普通的内存依赖规则。

## 3. 参考实现：Triton `tx81-insert-barrier`

源码：`triton_tx81_v3.6/third_party/tsingmicro/lib/Dialect/TsingMicroTx81/
Transforms/InsertBarrierPass.cpp`，pass 名 `tx81-insert-barrier`，位于
MK→Tx81 之后（`third_party/tsingmicro/backend/compiler.py:341`）。

设计（`Passes.td` 原文要点）：

- 该 IR 层没有 `memref.load/store`；**CPU op = 非 tx dialect 的 op**；
  DDR↔SPM 只经 RDMA/WDMA；其余 NPU 计算都在 SPM 上，硬件负责顺序。
- 只在两类情况插 barrier：
  1. **CPU op 使用可能别名某个 pending 异步写（RDMA/WDMA/NPU）的 buffer**；
  2. **RDMA 读的 DDR 可能被先前 WDMA 写过**（两个异步 DMA 引擎之间的
     DDR RAW）。
- 使用 value-based alias：把 operand 追溯到 base buffer，再按
  `allocation.offset` 区间判断 overlap。

实现要点：

- SPM：`ModuleMembarAnalysis`（`Analysis/Membar.cpp`）做区间 hazard
  分析；filter **抑制 tx↔tx、CPU→tx、CPU↔CPU**，只保留 tx→CPU。
  即：NPU 内部与 NPU→NPU 的 SPM 顺序交给硬件。
- DDR：维护 pending WDMA 写集合，RDMA 或 CPU op 读到可能 overlap 的
  origin 时插 barrier；遇到已有 barrier 就清空集合。
- 循环：`insertLoopCarriedSpmBarriers` 处理"同一次迭代里 CPU 先于 tx
  访问同一 SPM，下一次迭代 CPU 可能与上一次异步 NPU 重叠"；只在无法
  证明安全时在 yield 前插 barrier。
- 核心入口：kernel 开头若有 CPU 直接访问 SPM 且之前没有 barrier，插一次。
- 去重：`txBarrierBetweenLhsAndRhs` 保证一条 NPU→CPU 链上只插一个。
- 代价意识：所有规则都围绕"能证明安全就不插"，barrier 数量远少于
  "每个跨引擎操作一个"。

结论：Triton 的模型与我们目标一致——**barrier 服务于 CPU↔NPU（以及
DMA↔DMA 经 DDR）的同步，NPU 内部的 SPM 顺序不靠 barrier**。

## 4. TileLang 当前状态

### 4.1 手工 barrier 清单

`tilelang/tsingmicro/lib/Conversion/XtaToTx81/XtaToTx81.cpp`：

| 位置 | 场景 | 原因 | 统一 pass 能否推导 |
| --- | --- | --- | --- |
| `lowerFill`（:338） | global fill：`__Memset` 写 fill scratch → barrier → `__Wdma1d` 搬回 DDR | CT 写 SPM 与 WDMA 读 SPM（同一固定 scratch） | 能（tx81 层可见地址与大小） |
| `xta.sync`（:348） | 用户 `T.sync_threads()` | 用户语义 | 否，必须保留 |
| `lowerReduce`（:643） | `__GatherScatter` 后 | K64：异步 gather-scatter 会 hang | 能（按缺口规则） |
| `lowerAtomic`（:747/:755/:758） | atomic RMW 的 in/rdma/ct/wdma/out | 临界区 + 引擎顺序 | in/out 必须保留；中间三个可推导 |
| `lowerGemm`（:903/:914/:919） | channel norm 组 → barrier → gemm；gemm → barrier → dechannel → barrier | `__ChannelNorm` 内部是异步 gather-scatter；NE 读 scratch 前必须等 | 能（channel_norm → gemm 的区间与缺口规则） |

### 4.2 IR 特点

- 当前 tx81 IR 中没有"CPU 数据面"操作：所有数据操作都是 tx81 op
  （lower 成 CRT 调用），其余是 arith/llvm 地址计算。Triton 的
  "tx→CPU" hazard 在 TileLang 今天基本为空。
- 但 CRT 调用由 KCORE 顺序下发、引擎异步执行，所以**跨引擎 + 已知缺口**
  仍需要软件 barrier；这类 hazard 在 Triton 的 filter 中被抑制，不能
  直接照搬。
- `xta-to-tx81` 之后 SPM 地址已是常量（`kSpmBase + allocation.offset`），
  memref 已消失；DDR 地址来自 `llvm.load args[slot]`。统一 pass 放在
  tx81 层需要自己提取区间（见 §5.2）。
- emitter 只支持 `T.Parallel`，不支持 serial/scf 循环，因此当前不存在
  loop-carried hazard；设计仍保留该规则以便后续扩展。
- 没有 CPU 读回/trace 需求；kernel 退出是否需要最终 barrier 尚未验证
  （§6）。

## 5. 统一 pass 设计提案

### 5.1 位置

新增 `--tx81-insert-barrier`，插在 `--xta-to-tx81` 之后、
`--tx81-to-llvm` 之前（`tilelang/tsingmicro/codegen.py` 的 `_PASSES`）。

理由：只有到 tx81 层才看得到 lowering 内部生成的 `channel_norm`、
`dechannel_norm`、`gatherscatter` 以及 fill staging 的 memset/WDMA，
这些正是当前最需要 barrier 的地方；放 xta 层会漏掉它们。

### 5.2 需要的信息与提取方式

- SPM 地址：operand 多为 `arith.constant`（`kSpmBase + offset`），少量
  由 `arith.addi` 组合；常量折叠后取区间 `[addr, addr + size)`。
- 大小：按 op 属性计算
  - `tx81.gemm`：`dims = [M,K,N]`、`src_fmt`/`dst_fmt` → A `M*K`、B `K*N`、
    C `M*N`；
  - `tx81.channel_norm`/`dechannel_norm`：`shape`、`bit_width`；
  - `tx81.elementwise`/`unary`/`memset`/`rdma1d`/`wdma1d`：`count` + `fmt`；
  - `tx81.gatherscatter`：`bytes`、strides/iters → 取保守上界；
  - `tx81.reduce_*`、`cumsum`、`atomic`：count/shape + `fmt`。
- DDR origin：DMA 目标/源来自 `llvm.load args[slot]`；按 `slot` 归一化，
  同 slot 视为可能别名（无法精确到偏移时保守处理）。
- 引擎分类：NE = gemm；CT = elementwise/unary/reduce/gatherscatter/
  channel_norm/dechannel（gatherscatter 实际队列待确认，见 §6）；
  DMA = rdma/wdma/memset/memcpy；语义 barrier = `tx81.barrier` 及
  `atomic_barrier_in/out`。

### 5.3 插入规则（当前实现）

总原则：`__Barrier` 就是 `RcsWaitfinish()`，会排空 worker 的 6 条命令
队列，所以只在文档要求同步、或已知硬件缺口的地方插入；普通同 worker
SPM 跨引擎访问交给 NCC 依赖检测。实现位于
`tilelang/tsingmicro/lib/Transforms/InsertBarrier.cpp` 的 `analyzeFunc`。

**缺口 op（gap op）的定义**（依据 CRT 源码的 `RcsWaitfinish` 使用情况）：

- `channel_norm` / `dechannel_norm`：CRT 内部始终是异步 gather
  （`channelnorm.c` 里的 `RcsWaitfinish()` 被注释），总是按缺口处理；
- `memcpy`：`__Memcpy` 用 `cmd->GatherScatter(...)` + `RcsExecute` 实现，
  `RcsWaitfinish()` 被注释，**始终**是异步 gather，按缺口处理；
- `tx81.gatherscatter`：只有 lower 到 `__GatherScatterAsync` 时才是缺口。
  同步入口 `__GatherScatter` 末尾已经有 `RcsWaitfinish()`，**不插**额外
  barrier。pass 用 `--gather-scatter-async=true` 获知模式，必须与
  `--tx81-to-llvm=async-gather-scatter=true` 一起设置。默认 pipeline
  两者都开（异步入口为默认）；`TSM_ASYNC_GATHER_SCATTER=0` 时两者都不开。
  这两个选项由 `codegen.device_passes()` 统一生成，其它入口不得手写
  pass 列表。

**规则**：

- **R1（默认不插）**：同 worker SPM 上的跨引擎 RAW/WAR/WAW 由 NCC 依赖
  检测保证，不插 barrier（与 Triton 的 tx↔tx 抑制一致）。
- **R2（缺口 op 的消费者侧）**：在缺口 op（组）之后的**第一个非缺口
  数据 op 之前**插一条 barrier；不是"每条 gather 后都插"。
  - 连续缺口 op 之间默认不插：同一 queue（CT/TDMA）内顺序发射，中间再加
    barrier 是冗余同步点；但如果两者的 SPM 区间重叠（scratch 复用后常见），
    由 R2c 拆组并插 barrier；
  - 缺口 op 后已有 barrier（用户 `T.sync_threads()` 或 atomic barrier）
    时不再重复插；
  - 缺口 op 之后没有非缺口数据 op：只打印 `gap-end`，不插（kernel 退出
    是否需要同步仍是 R8 的开放问题）。
- **R2b（缺口 op 的生产者侧）**：缺口 op 读取的 SPM 区间若与尚未完成的
  GEMM 写区间重叠（典型是 dechannel 读 `__Gemm` 刚写的 C scratch），在
  缺口 op 之前插一条。当前只跟踪 NE 写（与 P3 之前 lowering 手插的
  gemm→dechannel barrier 对应）；DMA→gather 的顺序仍交给硬件。
- **R2c（缺口 op 的别名侧）**：连续缺口 op 若 SPM 区间重叠（scratch 复用后
  常见，例如 gather-scatter 写紧凑输出、后续 memcpy 再读同一区间），在
  第二个缺口 op 之前插 barrier 并把它作为新组的第一个成员
  （`gap-alias-sync`）。区间不重叠时仍按 R2 合并为一个组。

  **这条规则的必要性来自"同队列只保证发射序、不保证完成序"**：CT/RDMA 都是
  异步引擎，同一队列里相邻两条命令可以重叠执行，因此同 SPM 区间的写后读
  并不会因为"在同一队列"而自动安全；唯一保障是 NCC 的有界依赖窗口。详见
  [`tsm_mlir_tx81_worker_tile_model.md`](tsm_mlir_tx81_worker_tile_model.md)
  §4bis。

  判定细节（`InsertBarrier.cpp` 的 `aliasesPendingGap`）：只有**两端都是
  缺口 op**时才比较区间；`pendingGapAccesses` 累积**组内全部**缺口 op 的
  `[addr, addr+bytes)`，新 op 与其中任一条重叠即拆组，并在新 op 之前插一条
  barrier（同时清空 pending 集合）。

  覆盖边界（当前实现）：

  | 场景 | 处理 |
  | --- | --- |
  | 缺口 op ↔ 缺口 op，区间重叠 | R2c，插 barrier |
  | 缺口 op → 后续数据 op（含跨队列 CT→NE） | R2，**一律插**，不判区间 |
  | 缺口 op ← 之前 GEMM 写 | R2b，判区间 |
  | 普通数据 op ↔ 普通数据 op，区间重叠 | **不判**，交给 NCC（R1） |
  | 缺口组之后的第二条数据 op | 只保证第一条前有 barrier，其余靠 NCC |

  最后一行是理论上仍存在的缺口：同队列两条普通 DMA 访问同一 SPM 区间时，
  只依赖未公开的 16 条窗口。当前未出问题，是因为这类成对读写基本都被缺口
  op 的 barrier 隔开，且每轮命令数远小于窗口。要彻底消除，可把区间检测从
  "仅缺口 op"扩展到"所有同队列命令对"（代价是 barrier 变多），或者从源头
  消除缺口 op（`tsm_mlir_tx81_gemm_layout_native.md`）。
- **R3（DDR RAW/WAR）**：维护 pending WDMA 写集合；RDMA 读的 DDR origin
  与某一 pending 写同源时，在 RDMA 前插一条，并清空集合。
- **R4（CPU/SCALAR 直接访问内存）**：RISC-V CPU 的访问**绕过 NCC
  队列**，硬件无法替它排序。识别方式是**通用的**，不绑定具体 op：
  - 非 `tx81` dialect、且实现 `MemoryEffectOpInterface` 并带
    read/write effect 的 op 视为 CPU 访问（当前的 `llvm.load`、
    `llvm.store`，以及未来可能出现的 `memref.load/store` 等）；
    `LLVM::CallOp`（effect 未知）也保守视为 CPU 访问；
  - 纯地址计算（`arith.*`、`llvm.inttoptr`、`llvm.getelementptr`）没有
    memory effect，不会被误判；
  - 地址解析：常量指针的 `llvm.load`/`llvm.store` 可精确得到 SPM 区间；
    其他 CPU 访存 op 的地址无法解析 → 视为可能与所有 pending 写重叠
    （保守插 barrier）。
  - 规则：CPU 读的区间若与尚未完成的引擎写区间重叠 → 在该 CPU op 之前
    插一条 barrier（`cpu-sync`），并清空 pending；地址不重叠时**不插**
    （CPU 与 CT/NE 访问不同地址可以并发，已有 5/5 实验支持）；
  - "尚未完成的引擎写"包含**缺口 op（异步 gather-scatter）的 pending 写**：
    R2 只在缺口组之后的下一个数据 op 前排空，而 CPU 读可能排在那个数据 op
    之前（softmax 的 reduce 结果先被 CPU 标量读、再喂给 `subvs`）。漏掉这一类
    会让 CPU 读到异步写未完成的 `save_max`/`save_sum`，整行 exp/recip 变
    NaN（softmax 在 inner=32768 时间歇性出现，同步入口不复现）；
  - 同一批 CPU 读只插一条（第一条之后 pending 已清空）；
  - CPU 读不当作缺口 op 的消费者（它不入 NCC 队列），只按地址检查；
  - `llvm.store` 到 SPM 不在当前后端路径上；检测到时打印 `cpu-store`
    提示（K28：scalar SPM 写与 CT/DMA 不 coherent，需要 cache clean）。
- **R5（去重与幂等）**：同一 op 只插一次；同步点前一条已是 barrier 时
  跳过；对已插入过的 IR 再跑一遍插入 0 条。
- **R6（语义 barrier）**：`xta.sync` 与 `atomic_barrier_in/out` 原样保留，
  并清空 pending 状态；barrier 在分析中会清空 pending 状态。
- **R7（循环，预留）**：若将来支持 serial 循环，按 Triton 的
  loop-carried 规则处理，并允许把循环内 barrier 提升到 preheader。
- **R8（kernel 边界，待验证）**：若确认 launch 完成不保证 worker 排空，
  在 kernel 退出前补一条；当前只在 `gap-end` 时报告。

**场景速查表**：

| 场景 | 是否插入 |
| --- | --- |
| 缺口 op 后接普通数据 op（memcpy→wdma、norm→gemm、dechannel→copy） | 1 条，在消费者之前 |
| 连续缺口 op（A norm、B norm；gather 后接 memcpy） | 组后 1 条，中间 0 条 |
| 缺口 op 后已有 barrier | 0 条（已满足） |
| 缺口 op 后没有数据 op（`gap-end`） | 0 条（仅报告） |
| 同步 gatherscatter（默认入口） | 0 条（CRT 已 `RcsWaitfinish`） |
| memcpy（始终异步 gather） | 按缺口处理，见前两行 |
| 普通 tx→tx 同 SPM 区间 | 0 条（硬件保序） |
| WDMA 后 RDMA 读同一 DDR origin | 1 条，在 RDMA 前 |
| 缺口 op 读 pending GEMM 写 | 1 条，在缺口 op 前 |

注：汇总行的 `gap=N` 是**缺口组**的数量，不是缺口 op 的数量；连续缺口 op
算一组。

**IR 示例**：

```text
# K=128, N=128：两个 channel norm 连续，只有一个 norm→gemm barrier
tx81.channel_norm A
tx81.channel_norm B
tx81.barrier              # R2：缺口组之后、gemm 之前
tx81.gemm
tx81.barrier              # R2b：dechannel 读 gemm 写的 C scratch
tx81.dechannel_norm
tx81.barrier              # R2：dechannel 之后、copy 之前
tx81.wdma1d
```

```text
# reduce + 异步 gatherscatter（TSM_ASYNC_GATHER_SCATTER=1）
tx81.gatherscatter        # __GatherScatterAsync（缺口）
tx81.memcpy               # __Memcpy 也是异步 gather（缺口，与上一条同组）
tx81.barrier              # R2：整组之后、wdma 之前
tx81.wdma1d
```

```text
# reduce + 同步 gatherscatter（默认）
tx81.gatherscatter        # __GatherScatter 内部已 RcsWaitfinish，不是缺口
tx81.memcpy               # __Memcpy 是异步 gather（缺口）
tx81.barrier              # R2：memcpy 之后、wdma 之前
tx81.wdma1d
```

### 5.4 与现有 lowering 的迁移

1. 新增 pass，先提供"只分析、不插入"模式，输出每条 hazard 与建议插入点
   （P1 已按此完成；该模式在 P4 后移除，现在总是插入）；
2. 打开插入，与现有手工 barrier 并存时先去重（R5），确认设备结果与
   barrier 数量；
3. 逐项删除 lowering 中的手工 barrier：
   - `lowerGemm` 的 :903/:914/:919 → 由 R2 / R2b 接管；
   - `lowerReduce` 的 :643 → 由 R2 接管；
   - `lowerFill` 的 :338 → 保留（见 P3 状态：固定 scratch 的显式 staging，
     暂不由 pass 处理）；
   - `lowerAtomic` 的中间三个 → 保留（cross-tile 临界区的一部分）；
   - `xta.sync` 永远保留。
4. gather-scatter 性能：异步入口 `__GatherScatterAsync` 现在是默认
   （同步入口的 `RcsWaitfinish` 会排空 worker，影响性能）；同步入口保留
   为诊断选项（`TSM_ASYNC_GATHER_SCATTER=0`），只在发现新问题时用于对比。

### 5.5 配置与可观测性

- pass 总是插入 barrier，不再提供 `analysis-only` 模式：报告受
  **debug 级别**控制，只有 `debug=true` 时才打印（`--verbose` 在此之上
  增加逐 op 的引擎与 SPM 区间明细）。默认 pipeline 由
  `device_passes()` 按 TileLang 日志级别决定：`tilelang.set_log_level("DEBUG")`
  时传 `debug=true`，默认 INFO 下完全静默。手工调用时为
  `--tx81-insert-barrier=debug=true`；
  - 注：本仓库 LLVM 为 Release（assertions OFF，`-DNDEBUG`），
    `-debug`/`-debug-only` 未注册且 `LLVM_DEBUG` 被编译掉，因此用 pass
    option 承载同样的语义；
- `--gather-scatter-async=true`：表示 `tx81.gatherscatter` 会 lower 到
  `__GatherScatterAsync`，此时保留 gap barrier。默认 pipeline 打开它
  （异步入口是默认，见 P4）；同步入口（`TSM_ASYNC_GATHER_SCATTER=0`）
  自己已经等待，不插多余同步点；
- 统计输出：每类 hazard 的数量与插入数量，便于做性能回归；
- 测试：IR 层断言"同步 gather-scatter 后没有额外 barrier""异步
  gather-scatter 后有 barrier""同一区间不重复插入"；设备层跑全量套件
  并重复 gather-scatter 相关用例。

### 5.6 跨 worker / 跨队列审计（2026-11-05）

逐 op 核对 CRT 源码（`tilelang/tsingmicro/crt/lib/Tx81/`）的队列归属与
`RcsWaitfinish` 使用，确认当前实现是否满足手册的同步规则。

**基本语义**：

- `RcsExecute(&inst)` 只把命令写入该 `cmd_type` 对应的 queue（CT / NE /
  RDMA / WDMA / TDMA / SCALAR），**不等待执行**；
- `RcsWaitfinish()`（`__Barrier` 的实现）等待本 worker 已下发命令完成，
  是唯一的主动同步点；
- 因此除 `__GatherScatter`（同步入口）和 `__Barrier` 外，所有 CRT 入口
  返回时都可能有未完成的命令。

| tx81 op | CRT 实现（源码） | 命令 | 队列 | `RcsExecute` 后等待 | 备注 |
| --- | --- | --- | --- | --- | --- |
| `gemm` | `__Gemm`（`gemm.c`） | NE | NE | 否 | 异步矩阵乘 |
| `reduce_*` | `__Reduce*`（`reduce.c`） | Reduce | CT | 否 | `// RcsWaitfinish()` |
| elementwise / unary / convert | `__*VV`、`__INT*_FP32`（`arith.c` 等） | VV/VS/转换 | CT | 否 | 全部异步 |
| `memset` | `__Memset`（`memset.c`） | DataMove Memset；非零时再加 `XorVV` | TDMA + CT | 否 | 一条指令可能发多条命令 |
| `memcpy` | `__Memcpy`（`memcpy.c`） | `GatherScatter` | TDMA（待确认） | **否（异步 gather）** | 与 `__GatherScatterAsync` 同族 |
| `gatherscatter` | `__GatherScatter` / `__GatherScatterAsync`（`gatherscatter*.c`） | `GatherScatter` | TDMA（待确认） | 同步入口是；async 否 | K64 |
| `channel_norm` / `dechannel_norm` | `__ChannelNorm` / `__DechannelNorm`（`channelnorm.c`） | `GatherScatter` | TDMA（待确认） | 否 | 每条内部 1~2 条 gather |
| `rdma1d` / `wdma1d` | `__Rdma1d` / `__Wdma1d`（`rdma.c`/`wdma.c`） | RDMA / WDMA | RDMA / WDMA（LSU） | 否 | DDR↔SPM |
| `cumsum` | `__CumsumPad`（`cumsum.c`） | 组合 `__Memcpy`/`__Memset`/`__AddVV`/`__GatherScatter` | 混合 | 内部最后一条不是未完成的 gather | 见 §6 |
| `barrier` | `__Barrier`（`barrier.c`） | `RcsWaitfinish()` | 全 worker | 是（排空） | 不能跨 worker |
| `atomic_barrier_in/out` | `atomic_barrier_in/out.c` | 跨 tile 锁 | 跨 worker | — | atomic 临界区 |
| CPU/SCALAR 访存 | 任意非 `tx81` 且带 memory effect 的 op（当前是 lowering 生成的 `llvm.load`，无 CRT 调用） | 直接 AXI 访问 SPM | RISCV CPU | 是（CPU 指令本身） | 不走 NCC 队列，需 R4 |

审计结论：

1. **同队列**（CT 内部、RDMA 内部、WDMA 内部等）：顺序发射，不需要
   barrier。
2. **同 worker、不同队列、同 SPM**：NCC 用 48 个逻辑 bank 做依赖检测，
   手册明确同 worker 内由硬件保证顺序 → 不需要 barrier（R1）。
3. **例外（K64）**：异步 GatherScatter 命令与后续 CRT 调用重叠会 hang。
   命中这条路径的 CRT 入口有三处：`__GatherScatterAsync`（可选）、
   `__Memcpy`（**始终**）和 `__ChannelNorm`/`__DechannelNorm`（**始终**）。
   因此 `tx81.memcpy` 必须和 channel norm 一样按缺口处理；这是本次审计
   发现的遗漏，已修复并在 §5.3 的规则和测试中体现。
4. **DDR**：WDMA→RDMA 是跨队列 RAW，DMA 地址历史只有 16 条，pass 按 R3
   在 RDMA 前插 barrier。WDMA→WDMA、RDMA→WDMA 与 Triton 参考实现一致，
   交给 DMA 队列/地址 overlap 检测。
5. **跨 worker / 跨 tile**：手册明确"worker 之间默认没有依赖关系"，
   且 `__Barrier` 的实现只是 `RcsWaitfinish()`（worker 内排空），**不能**
   用来同步不同 worker。当前所有非 atomic 算子只访问本 tile 的 SPM 和
   本 tile 的 DDR 分片；唯一的跨 tile 交互是 atomic，它使用
   `__AtomicBarrierIn/Out`。前端没有暴露 remote tile SPM/DTE 访问，因此
   没有未保护的跨 worker 路径；pass 也不插入跨 worker barrier（插了也
   无效）。
6. **`cumsum`**：内部组合了异步 `__Memcpy`/`__AddVV` 和同步
   `__GatherScatter`；结束命令不是未完成的 gather，所以 pass 不把它当
   缺口。其内部跨队列顺序仍依赖硬件，大规模负载未验证（见 §6）。
7. **CPU/SCALAR 直接访问 SPM**：外层广播的 elementwise lowering 用
   `llvm.load` 在 RISC-V CPU 上直接读 SPM（`xta-to-tx81` 生成），完全
   绕过 NCC 队列，硬件无法替它排序。审计前完全没有覆盖：RDMA 写 SPM
   后 CPU 立即读，可能读到旧值。本次审计新增 R4，按地址区间判断并在
   重叠时插 barrier（`cpu-sync`）。CPU 与 CT/NE 访问**不同**地址是否
   可以并发，文档未明确说明；初步实验（`dev_dbg/barrier/
   probe_cpu_disjoint.py`，device 24）构造了"先 drain b、再启动 a 的
   RDMA、CPU 同时读 b"的 kernel：pass 报告 `cpu-syncs=0`，设备 5/5 结果
   正确，说明地址不重叠时可以并发。该实验规模小，仍需要更大负载验证
   （见 §6）。

## 6. 开放问题

1. 异步 gather-scatter hang 的触发集合：只有跨引擎/跨 queue 的后续指令
   触发，还是同队列的后继 gather 也会？这决定 R2 能否放宽到"仅在跨引擎
   消费者前插"，直接影响性能。
2. gather/scatter 实际走 CT 还是 TDMA 队列（手册把片内格式变换归 TDMA，
   而 DTE 才明确写 4D gather/scatter）——决定队列深度与反压行为。
3. DMA 的 "16 条历史" 是否覆盖 CT 类命令、溢出后的策略；决定 R3 的保守
   程度。
4. kernel 正常退出时，launch 完成是否等价于 worker 排空（R8 是否需要）。
5. tx81 IR 中 DDR origin 的追踪精度（`args[slot]` + 偏移 vs 仅 slot）。
6. 跨 tile 同步不在本 pass 范围：atomic 已用 `__AtomicBarrierIn/Out`，
   `__Barrier` 本身也声明为 full-cluster，但其跨 worker 语义需单独确认。
7. 同一 cmd queue 内两条命令访问同一 SPM 区间（RAW/WAW）时，NCC 是否保证
   顺序？该保证是否覆盖 CT 类（gather/scatter/channel norm），16 条历史的
   条目按命令还是按 descriptor 计，溢出后策略如何？这四点决定
   `gap-window` 方案能否成立（见 `tsm_mlir_tx81_worker_tile_model.md` §4bis.5）。
8. `__Memset` 的 DataMove Memset 命令（以及非零值的 `XorVV`）是否与
   GatherScatter 一样存在跨队列重叠缺陷？当前不按缺口处理，只依赖
   硬件；需要厂商确认。
8. `__CumsumPad` 内部由多条异步 `__Memcpy`/`__AddVV` 和同步
   `__GatherScatter` 组成，中间存在跨队列重叠；小规模设备测试通过，
   大规模负载下是否安全未验证。
9. CPU（SCALAR）与 CT/NE 并发访问**不同** SPM 地址是否安全？当前 pass
   只在地址区间重叠时插 barrier（`cpu-sync`）。初步实验
   （`dev_dbg/barrier/probe_cpu_disjoint.py`）5/5 通过，支持"不同地址可
   并发"；仍需更大规模/压力实验确认（2026-11-05 提出）。
10. CPU 写 SPM 的路径当前不存在；若将来引入，K28 已指出 scalar SPM 写
    与 CT/DMA 不 coherent，需要专门的 cache clean 方案。

## 7. 建议的下一步

1. 先实现只读分析 pass（P1）：在 tx81 层解析地址/大小/引擎，输出
   hazard 报告，不改 IR；用它验证 §5.2 的信息提取是否完整。
2. 实现插入（P2）并与手工 barrier 对照，确认设备结果与 barrier 计数；
3. 逐步删除 lowering 手工 barrier（P3）；
4. 在 P3 稳定后做 async gather-scatter + R2 的实验（P4），按 §6.1 的
   结论决定默认值。

### P1 实现状态（2026-11-05）

P1 已落地，`--tx81-insert-barrier` 注册在 `tsm-opt`：

- 代码：`tilelang/tsingmicro/lib/Transforms/InsertBarrier.cpp`
  （header `include/tx81/Transforms/InsertBarrier.h`）；
- 位置：`--xta-spm-allocate`、`--xta-to-tx81` 之后（目前不进入默认
  pipeline，需要显式调用）；
- 选项（P1 当时）：`--analysis-only`（默认 true）、`--verbose`（逐 op
  打印引擎与 SPM 区间）；`analysis-only` 在 P4 后已移除，pass 现在总是
  插入，报告只在 `debug=true`（TileLang DEBUG 日志级别）时打印；
- 输出：每个函数一行汇总
  `func @kernel: data=... gap=... gap-syncs=... ddr-syncs=... unknown=... existing-barriers=...`，
  以及每条建议同步点的 `gap-sync:` / `ddr-sync:` 行；
- 现有 barrier 只计数、不抑制报告（§4.1 的手工 barrier 在 P3 删除后，
  报告值即为需要插入的数量）；
- 地址/大小提取：SPM 地址取 `arith.constant`（必要时叠加 `addi`），大小
  按 op 属性计算；DDR 以 kernel-arg 载入值（`args[slot]`）为 origin；
  `unknown` 统计无法解析的地址。
- 测试：`testing/python/tsingmicro/test_tsingmicro_barrier.py`（7 例）——
  plain GEMM 无 hazard；K > 64 的 channel norm → gemm 前需要 barrier；
  N > 64 的 dechannel → 后续 copy 前需要 barrier；inner-axis reduce 的
  gatherscatter（当时按缺口处理）；elementwise 无 hazard；WDMA→RDMA 的
  DDR RAW；`analysis-only=false` 明确报错（该选项后来移除）。
- 已验证的当前 IR 结果：16³ GEMM `gap=0`；K=128 `gap=1`；N=128
  `gap=2`；reduce `gap=1`；atomic 与 elementwise `gap=0`；DDR 探针
  `ddr-syncs=2`。与 §4.1 手工插入位置一一对应。

### P2 实现状态（2026-11-05）

P2 在 P1 的分析结果上执行插入：

- 当时通过 `--tx81-insert-barrier=analysis-only=false` 在每个记录的同步点
  之前插入 `tx81.barrier`；汇总行增加 `inserted=N`（该选项后来移除）；
- 去重：同一 op 只插一次；若同步点前一条指令已经是 barrier，则跳过。
  因此在当前"lowering 已手工插 barrier"的 IR 上，gap 类同步点会被识别为
  已满足（`inserted=0`），只有 DDR RAW 等尚未覆盖的点会新增；
- 插入发生在 `--tx81-to-llvm` 之前，`tx81.barrier` 仍按既有路径 lower 为
  `__Barrier`；
- 测试（`test_tsingmicro_barrier.py`，9 例）：默认不修改 IR；DDR RAW 用例
  插入 2 个 barrier；channel norm 用例因已有 barrier 而插入 0 个。
- 后续：P3 删除 lowering 手工 barrier 并接入默认 pipeline（见下）。

### P3 实现状态（2026-11-05）

P3 把 barrier 插入迁到统一的 pass 并接入默认 pipeline：

- lowering 中删除的手工 barrier：
  - `lowerReduce` 的 gather-scatter 后 barrier（由 R2 接管）；
  - `lowerGemm` 的 norm→gemm barrier、gemm→dechannel barrier、
    dechannel→copy barrier（由 R2 / R2b 接管）。
- 保留的 barrier（语义性，不属于通用 hazard）：
  - `xta.sync`（用户 `T.sync_threads()`）；
  - `lowerAtomic` 的 `atomic_barrier_in/out` 与中间三条（cross-tile
    临界区内的 staging，暂不由 pass 推断）；
  - `lowerFill` 的 global-fill staging（memset → 固定 scratch → WDMA）。
- 默认 pipeline 变为
  `--xta-spm-allocate --xta-to-tx81 --tx81-insert-barrier --tx81-to-llvm`
  （`tilelang/tsingmicro/codegen.py`；异步实验时 barrier pass 追加
  `gather-scatter-async=true`），`tx81.mlir` 缓存阶段包含插入后的
  barrier。
- 语义变化：barrier 现在会清空 pending 状态（P1 阶段为了对"无 barrier
  的 IR"计数而忽略它们）。插入仍是幂等的：第二次运行不会重复插入。
- 设备验证：全量 project 套件通过（见 progress 日志）；K=128 插入 1 条
  （norm→gemm），N=128 插入 3 条（norm→gemm、gemm→dechannel、
  dechannel→copy），plain GEMM 与 elementwise 为 0。reduce 在同步入口下
  插入 0 条（P4 修正，见下），异步入口下插入 1 条。

### P4 实验状态（2026-11-05）

- 增加实验开关：`--tx81-to-llvm=async-gather-scatter=true` 让
  `tx81.gatherscatter` 调用 `__GatherScatterAsync`；`codegen.py` 通过
  `TSM_ASYNC_GATHER_SCATTER=1` 同时向 barrier pass 传
  `gather-scatter-async=true`，内核缓存键包含该环境变量，不会复用按另
  一种模式编译的 ELF。**异步入口现在是默认**（同步入口的 `RcsWaitfinish`
  排空 worker、影响性能）；`TSM_ASYNC_GATHER_SCATTER=0` 回到同步入口，
  仅用于新问题对比。
- 插入规则按实际同步语义收敛（不再一律在 gather-scatter 后插 barrier）：
  - 同步入口 `__GatherScatter` 自带 `RcsWaitfinish()`：pass 不插
    gap barrier（`inserted=0`）；
  - 异步入口 `__GatherScatterAsync`：pass 在其后的第一个数据 op 前插
    barrier（K64 缺口）；
  - `channel_norm`/`dechannel_norm` 内部始终异步，始终按缺口处理。
  因此 barrier 只出现在确实需要同步的指令之间，符合文档原则。
- `analysis-only` 选项已移除：pass 总是插入，报告改为只在 `debug=true`
  （TileLang DEBUG 日志级别）时打印，`--verbose` 只增加逐 op 明细。
- 设备 24 结果：
  - 小范围：reduce（inner-axis gather）、K=128（channel norm）、N=128
    （dechannel），每个用例 5 次重复、每次 3 次执行：15/15 PASS，无 hang；
  - 全量 project 套件（`TSM_ASYNC_GATHER_SCATTER=1`）：278 tests /
    272 passed / 6 skipped / 0 failed，无 hang，耗时与同步基线相同
    （约 243s vs 243s）。
- 局限：Triton 的 hang 出现在 flash-attn 规模（每轮 11~21 条 gather、
  上千 descriptor）；TileLang 当前内核没有循环、gather 数量少，因此
  当前全量通过不能证明大规模负载下安全。尽管异步已是默认，K64 的 gap
  barrier 必须保留；如果新负载出现 hang，用 `TSM_ASYNC_GATHER_SCATTER=0`
  切回同步入口做对比，并向厂商确认 int8/gather 的硬件行为。
- 环境限制：本容器的 `kernel.dmesg_restrict=1` 且没有内核日志，
  `tsm_smi` 报 driver/library 版本不匹配（库 V0.30902.8 vs 内核模块
  0.29842.5），因此无法做内核/SMI 层面的 hang 监控。

## 8. 参考

- 《TX81芯片用户手册 V1.0》§6.1.1.5 NCC、§6.1.1.9 SPM1
- `doc/TX81/tx81-kcore-ncc-instruction-flow.html`（保序机制一节）
- `triton_tx81_v3.6/third_party/tsingmicro/lib/Dialect/TsingMicroTx81/
  Transforms/InsertBarrierPass.cpp`
- `triton_tx81_v3.6/third_party/tsingmicro/include/Analysis/Membar.h`
- `triton_tx81_v3.6/docs/backend/tsingmicro-ncc-dispatch-model.md`
- `triton_tx81_v3.6/docs/backend/tsingmicro-async-gatherscatter-ncc.md`
- `tilelang/tsingmicro/crt/lib/Tx81/barrier.c`、`gatherscatter.c`、
  `channelnorm.c`
