# TX81 软件流水线（num_stages）调研

调研 TileLang TX81 后端对 `T.Pipelined(num_stages=2/3)` 的支持现状，并对照
Triton 后端已落地的 `MKPipelinePass` 给出差距清单与实施建议。

Last updated: 2026-11-17.

## 1. 结论摘要

- TileLang 侧**已实现 staging 多槽轮转**（K86，§5ter）：emitter 按 kernel 的
  `num_stages` 分配多个暂存槽并逐步轮转。它是**多缓冲，不是三段式软件流水**，
  因为唯一等待原语会排空整个 worker，无法只等本段。
- Triton 侧是真正的三段式（prologue / kernel / epilogue + 轮转索引），但只在
  `TRITON_PIPELINE=1` 下启用，且该开关同时把 gather-scatter 切成异步；此时
  **零 barrier**，正确性完全依赖 NCC 的 16 条地址历史窗口。实测收益仍为 0
  （§5ter.3e）。
- 两条捷径已被实验排除（§5）：gap barrier **不能删**（async gather-scatter
  是已知硬件缺口，K64）；缩小 tile 以避开 channel norm 的代价是 5.4×。
  2026-11-13 复核：`minimal` 当年 30% 的收益已被 K84/K85 结构性吸收，今天
  只剩 1–2%（§5ter.5b）。
- 另有一个与流水无关但同样重要的发现：分块 GEMM 每个 K 步都对 B 做一次
  `channel_norm`、对 C 做一次 `dechannel_norm`（N > 64 时），累加器本可以
  在 blocked 布局里跨 K 步保持，只在最后反变换一次。
- **更新（2026-11-13）**：staging 多槽轮转已实现（§5ter），但实测无收益并
  由 kernel 的 `num_stages` 控制。原因不是实现有误，而是这一步 **DDR 带宽受限**：GEMM 只有 DMA
  时长的一半，早已重叠在 DMA 的影子里，理论上限只有 1–5%。
- **更新（2026-11-13，§5quater）**：DMA 效率这条路已关闭——1 KB 行已经是同
  并行度连续读的 94%，2 KB 只多 5%，而 512 B 会掉 17%。减少字节这条路仍有
  -33% 的理论空间，但被 SPM 挡住：链式累加器在 SPM 里占两份，`bm>256` 或
  `G>1` 的形状都会被拒绝。下一个使能项是"累加器只占一份 SPM"。
- **现状速查（2026-11-17，§9）**：TX81 不跑
  `PipelinePlanning`/`InjectSoftwarePipeline`，`num_stages` 只由 emitter
  的多槽轮转消费（K86）。生效条件窄（body 必须是「copy 进 shared + 一个
  gemm」），不满足时**静默退回单槽**；手工 `stage`/`order` 在 TX81 上无效。
  「下一槽加载与当前槽计算并行」本来就已经由 NCC 跨队列检测实现，每步剩下
  的那条 barrier 是同迭代内 `norm → gemm` 的 gap 语义，与槽位无关（§9.5b）。

## 2. TileLang TX81 现状

### 2.1 `num_stages` 被忽略

> 本节记录 **K86 之前**的状态，保留作为历史对照。K86 之后 staging 缓冲会按
> `num_stages` 轮转（§5ter），当前实现形态、生效条件与复核结论见 §9。

`tilelang/tsingmicro/emit/emitter.py:387`：

```python
if binding is None:
    # A serial loop is unrolled: the TX81 tile ops are static, so a
    # K-block loop becomes one copy/gemm sequence per iteration. A
    # T.Pipelined loop carries num_stages in its annotations; the
    # stages are not double-buffered yet, so the sequence is emitted
    # in order and the barrier pass preserves the data dependencies.
    extent = self._static_extent(stmt)
    for index in range(extent):
        self._loop_consts[stmt.loop_var] = index
        self._emit_stmt(stmt.body)
```

`T.Pipelined` 在 TIR 里就是一个带 `num_stages` annotation 的 `T.serial`
（`docs`/`TIRX` 层），emitter 展开时既不读该 annotation，SPM 分配器
（`XtaSpmAllocate.cpp`）也没有多槽概念。

### 2.2 全量 barrier

`crt/lib/Tx81/barrier.c`：

```c
// Full-cluster barrier: synchronizes all tiles on the chip.
void __Barrier() { RcsWaitfinish(); }
```

而 `RcsWaitfinish()`（`tx81-intrisic/instr_rcs1/src/instr_adapter.c:3169`）
是轮询 `GR_CSR_CONTROL_ADDR` 的 task-status 位直到整个 worker 空闲：

```c
uint8_t RcsWaitfinish() {
#ifdef USING_RISCV
    while (RcsGetCsrTaskstatus() != 1) { }
#endif
    return 1;
}
```

即一次 barrier = 一次全排空，流水重叠无从谈起。

### 2.3 实测形态

以 256x256x256、tile `(128,128,64)`、`num_stages=2` 为例，展开后每个 K 步
（`emit` + `--xta-spm-allocate --xta-to-tx81 --tx81-insert-barrier`）是：

```text
rdma4d A → rdma4d B → channel_norm B → barrier → gemm → barrier
        → dechannel_norm C → barrier → rdma4d A → …
```

整段共 12 条 `tx81.barrier`（4 个 K 步），每步 3 条。`InsertBarrier` 的
`gap-sync` / `producer-sync` / `gap-alias-sync` 规则在串行展开下是必要且
保守的：它不知道相邻两步可以重叠。

### 2.4 顺带发现：每个 K 步都做 channel norm

上面同一段 IR 里，`channel_norm B` 与 `dechannel_norm C` 出现在**每一个**
K 步。原因：分块 GEMM 复用整块 GEMM 的 lowering，而 N > 64（或 N 不是
对齐 tier）时该路径会对 B 做 channel norm、对 GEMM 输出做 dechannel。
累加器其实可以整个 K 循环都保持在 blocked 布局，只在循环结束后
dechannel 一次；B 也可以每个 tile 只 norm 一次（若 B tile 跨步复用）。

这条与流水线正交，但同样影响基线：只要 `block_N > 64`，每步就多两次
整块布局变换。当前基线里大 shape 的赢家 `(256,512,512,1)` 正是这种情况，
说明现有数字里包含这部分可优化开销。

## 3. 参考实现：Triton `MKPipelinePass`

源码：`triton_tx81_v3.6/third_party/tsingmicro/lib/Conversion/MKPipeline/MKPipelinePass.cpp`
（2006 行）。

### 3.1 适用条件与选项

`Passes.td`：

```tablegen
def MKPipelinePass : Pass<"mk-pipeline", "mlir::ModuleOp"> { … }
  Option<"numStages", "num-stages", "unsigned", /*default=*/"2u", …>,
  Option<"maxStages", "max-stages", "unsigned", /*default=*/"4u", …>,
```

- 触发目标：含 **≥1 个 DDR→SPM `memref.copy`** 且 **≥1 个 `mk.dot`** 的
  innermost `scf.for`。
- 深度来源：循环属性 `tt.num_stages`（前端 `tl.range(..., num_stages=N)`），
  否则用全局 `num-stages`；超过 `max-stages` 时告警并截断。
- `n <= 1` 直接跳过。全篇按 `numStages - 1` 参数化，因此 `[2, 4]` 都支持。

### 3.2 多缓冲与 256 B 槽间距

- 把 `memref<T>` 的 base alloc 换成 `memref<N x T>`；prologue/kernel 里用
  `memref.subview` 取槽，compute 侧用 `extractIdx` 取槽。
- **槽间距必须 256 B 对齐**（`kSpmOperandAlignment`）：`AllocateSharedMemory`
  只保证 alloc 的**基址**对齐，而 `8x8xf16 = 128 B` 这类小 tile 的槽 1..N-1
  会错位，GEMM 操作数随之错位。做法是分配一维 flat buffer（总长 =
  N × 补齐后槽字节），再用 `memref.reinterpret_cast` 得到
  `memref<N x d0 x d1, strided<[P, d1, 1]>>`；subview 出的槽类型与不补齐时
  完全一致，下游无感。不需要补齐时保持 identity layout。
- 新增的 alloc 插在 `spmd-allocate-shared-memory` **之前**，让既有分配器
  自动补 `allocation.offset`。

这与本项目已知的 SPM bank-word 约束一致（K63/T4.5：NE 读写 2048-bit
bank word，SPM 指针必须 256 B 对齐）。

### 3.3 三段式与索引推进

- **prologue**：`numStages - 1` 次预取，每次包在 `scf.if (iv < ub)` 里，
  处理尾部越界。
- **kernel loop**：从 `lb + (numStages-1)*step` 开始，每轮 load `iv`、
  compute `iv - (numStages-1)*step`。
- **epilogue**：`numStages - 1` 次排空。
- 两个循环携带值 `insertIdx` / `extractIdx`，按 `numStages` 选最便宜的推进：
  `N == 2` 用 `arith.xori`，2 的幂用 `andi`，其他用 `cmp + select`（避免把
  除法器单元留在主循环）。
- 在飞缓冲数 = `numStages - 1`，因此更深的流水线按 `(N-1)` 倍消耗 SPM。

### 3.4 为什么可以不插 barrier（关键结论）

`MKPipelinePass.cpp:1691` 附近明确写出（译文）：

> `mk.barrier` 只有一个来源：`dsa.DistributedBarrierOp`，语义是跨 tile 的
> 全局同步。单 tile 的 matmul 调用它会等所有协作 tile 到达，而 grid 里
> 没有其他参与者，于是 `__Barrier()` 永不返回（栈上是
> `txStreamSynchronize → Stream::finish → Event::awaitCompletion` 死循环）。
> 正常（未流水）版本的 tx/LLVM IR 里一次 `tx.barrier` 都没有，完全靠硬件
> stream 的 FIFO 顺序保证 `__Rdma`/`__Gemm`/`__Memset` 之间的 program-order
> 依赖。流水化改写只是 SSA 层面的多缓冲切分，同样不需要显式 barrier。

注意 `Passes.td` 的描述仍写着 "mk.barrier is inserted between copy and
compute in each unrolled stage"，与代码不符：代码里两处 barrier 都被注释掉
并附有上述说明。**以代码为准。**

**这条结论不能无条件照搬到 TileLang**：本项目记录了异步 gather-scatter
族的 gap 缺陷（K64：`__GatherScatterAsync`/`__Memcpy`/`__ChannelNorm` 与后续
CRT 调用重叠时可能挂死），我们的 barrier pass 正是为此插入 gap barrier。
流水化后应保留"仅针对 gap op"的同步，而不是整体取消。

### 3.5 其他工程细节

| 机制 | 作用 |
| --- | --- |
| `emitPerBankPreInits` | 把 OOB zero-fill 从"每轮一次"提到"循环外每槽一次"（需两个前提：fill 覆盖整个 base alloc、触发条件循环不变）。1024x64 f16 单次 fill 128 KB，K=8 时写量 1 MB → 256 KB |
| `hoistLoopInvariantPureOps` | 迭代式 LICM，把边界 mask 链提到循环外，避免 prologue/load/compute 三处各克隆一份 |
| `buildLoadOnlyOps` | 不动点分析，跳过"只服务 load"的子图，避免 compute 阶段重复发 DMA |
| `cloneDefChainInLoopBody` | 把 copy 的源地址依赖链一起克隆进 load 路径 |
| `sanitizeScfIfs` / `dedupIfYields` | 清理克隆产生的重复 `scf.yield` |

## 4. 差距清单

按依赖顺序排列。P0 是不做就没有流水线；P1 是做完 P0 之后才有意义。

| # | 优先级 | 工作 | 说明 |
| --- | --- | --- | --- |
| 1 | P0 | 保留 K 循环结构 | 现在 emitter 把静态 `T.serial` 展开成静态 op 序列；**运行期上界**已经走 `xta.loop`（Phase 4a，落成 `scf.for`），见 `tsm_mlir_tx81_dynamic_shape.md`。多缓冲仍需要循环携带的 `insertIdx`/`extractIdx`，以及把静态上界的流水线也切到真实循环体 |
| 2 | P0 | SPM 多槽分配 | `XtaSpmAllocate` 需识别"被 K 循环反复写的 staging buffer"，分配 `(N-1) × tile` 并保证每槽 256 B 对齐（K63 同类问题）。容量超限要在编译期报错 |
| 3 | P0 | 三段式改写 | prologue 预取 `N-1` 块（含边界判断）、kernel 体 load `iv` / compute `iv-(N-1)`、epilogue 排空 |
| 4 | P0 | 流水路径的 barrier 策略 | 当前每步 3 条全排空 barrier。§5.1 已证明 gap barrier **不能删**（channel norm 内部是异步 gather-scatter），所以多缓冲必须保留它、把排空挪进可重叠的窗口 |
| 5 | P1 | 每 K 步 channel norm 的消除 | 累加器跨 K 循环保持 blocked 布局，循环结束后 dechannel 一次；B tile 能复用时只 norm 一次（见 §2.4） |
| 6 | P1 | fill 提升与 LICM | 对齐 Triton 的 `emitPerBankPreInits` 与 `hoistLoopInvariantPureOps`，减少每轮填充与描述符链 |
| 7 | P2 | `num_stages=3` | 成本主要是参数化与 SPM 容量；在飞缓冲 `N-1=2` 份，512³/f16 的单缓冲 A+B 已接近 2.95 MB 上限，需要先确认能放下 |

## 5. 实验记录（2026-11-12，设备 23）

在分块 GEMM 上做了三组 A/B，结论修正了 §4/#5 的优先级。

### 5.1 gap barrier 不能去掉（**重要**）

用 `TSM_BARRIER_MODE` 把 barrier pass 的规则降级，对比正确性与耗时
（2048³、tile `(256,512,128)`、f16、30 次 launch 取均值）：

| 模式 | 去掉的规则 | 耗时 | 相对 | 正确性 |
| --- | --- | --- | --- | --- |
| `full` | — | 1.5649 ms | — | PASS ×10 |
| `no-producer` | gemm→gap op 的读等待（A 档） | 1.5578 ms | +0.5% | PASS ×10 |
| `minimal` | 全部 gap/producer（B/C 档） | 1.1976 ms | **+30.7%** | PASS ×10 |

`minimal` 看起来诱人，但**这是不安全的**，证据在 CRT：

```c
// crt/lib/Tx81/channelnorm.c:41-44
dm->GatherScatter(&dm_param, src, dst, elem_size, &src_it, &dst_it);
RcsExecute(&dm_param);
// RcsWaitfinish();        ← 被注释掉
```

`__ChannelNorm` / `__DechannelNorm` 内部 4 处 gather-scatter 全是异步且**不等待**，
而它写的 `dst` 正是紧随其后 GEMM 读的 `srcB`。所以：

- `gap-sync` 是正确性必需，不是保守浪费。
- `minimal` 下的 PASS 是时序侥幸（GEMM 发射与 CGRA 完成的窗口恰好没撞上），
  在 flash-attention 规模或不同负载下会错值或挂死——即 K64 记录的现象。
- **`TSM_BARRIER_MODE=minimal` 只作为诊断开关，禁止用于产出。**
- A 档只有 0.5%，不值得为它增加复杂度。

### 5.2 靠缩小 tile 消除 channel norm（不可行）

`block_N = 64` 并不能消除 norm：A 的 channel 轴是 `bk`，`bk > 64` 时仍需要。
只有 `bn <= 64 且 bk <= 64` 才完全没有 norm。实测 2048³：

| tile | 耗时 | TF/s |
| --- | --- | --- |
| (256, 64, 64)（无 norm） | 8.4995 ms | 2.02 |
| (256, 128, 64) | 5.5862 ms | 3.08 |
| (256, 512, 128)（每次 3 个布局变换） | 1.5756 ms | 10.90 |

为了省掉 norm 而缩小 tile 要付 **5.4×**，方向作废：布局变换的成本远小于
GEMM tile 效率的损失。

### 5.3 由此得出的优先级

“去掉 barrier / 缩小 tile”两条捷径都被否掉，剩下唯一正确的方向是
**真正的多缓冲（§4 的 P0）**：保留 gap barrier（其语义必需），但让 norm
写槽 B 的同时 GEMM 读槽 A，使排空的代价落到一个可重叠的窗口里，而不是
完全串行。§4 的 #5（累加器跨 K 循环保持 blocked 布局）也值得做——它直接
减少每步一个布局变换和一条 producer-sync。

## 5bis. 专项：channel_norm→gemm 的 barrier 能否去掉（2026-11-13）

用户提出 `minimal` 的 31% 收益可观，要求深入调查。结论：**收益真实，但不
来自 norm→gemm 这一条；根因是每步三次全排空叠加，且没有更轻的等待原语。**

### 5bis.1 逐条拆解（2048³，tile `(256,512,128)`，f16，20–40 次取均值）

| 模式 | 去掉的 barrier | 条数 | 耗时 | 相对 |
| --- | --- | --- | --- | --- |
| `full` | — | 12 | 1.5648 ms | — |
| `no-producer` | gemm→gap 读等待 | 4 | 1.5593 ms | +0.4% |
| `skip-norm-gemm` | norm→gemm 的 gap-sync | 4 | 1.5504 ms | **+0.9%** |
| `skip-gap-before-dma` | 迭代间 dechannel→rdma4d | 3 | 1.4084 ms | **+11%** |
| `minimal` | 全部 | 12 | 1.1896 ms | **+30.7%** |

关键观察：**单删一条最多 11%，全删 31%**，收益超线性叠加 —— 瓶颈不是某一条
barrier，而是"每步 3 次全排空"的乘积效应。所以"只去掉 norm→gemm"这条路
价值有限（<1%）。

### 5bis.2 为什么不安全（两条独立证据）

1. **CRT 层**：`channelnorm.c` 内部 4 处 `RcsWaitfinish()` 全被注释，gather/
   scatter 是异步的，而它写的正是下一步 GEMM 读的 `srcB`。`gap-sync` 是
   正确性必需。
2. **NCC 层**（`triton_tx81_v3.6/docs/backend/tsingmicro-async-gatherscatter-ncc.md`
   §5）：gather/scatter 走 **CT 队列**、gemm 走 **NE 队列**，跨队列只有
   round-robin，顺序依赖 NCC 的依赖检测；检测窗口是 **16 条 DMA 地址历史**。
   flash-attn 每轮 11–21 条 gather，远超窗口 → 丢依赖 → hang（K64）。
   我们的 tiled GEMM 每轮约 4–6 条 DMA 类命令，**恰好落在窗口内**，所以
   `minimal` 现在能稳定通过 —— 但这是"窗口侥幸"，不是被保证的语义。

推论：`skip-norm-gemm` / `minimal` 在**当前形状**上可复现地通过，但它们
依赖一个未文档化的 16 条窗口，不能作为生产默认。

### 5bis.3 没有更细的等待原语

查 `tx81-intrisic`：`instr_adapter_plat.h` 只暴露
`RcsWaitfinish` / `RcsWaitfinish_bywork`（按 **worker**，不是按队列），
`RcsStream::WaitStream` 只有声明、无实现；CSR 只有全局
`task_done` 位（`GR_CSR_CONTROL_ADDR` bit 8）。**硬件层面不存在"只等 CT
队列"或"只等某条 gather"的手段**，一次同步必定是整 worker 排空。

2026-11-13 又在 `tx81_kcore` 与 `tx81-intrisic` 源码里逐条复核了全部等待
候选（`RcsGetCsrIbcounter`、`pmu_check_engine_status`、硬件的
`serial_mode` 依赖检测），结论不变，明细见 §5ter.3c；GPU 侧的对照见
§5ter.3d。

### 5bis.4 由此确认的推断

`minimal` 的加速本质是"排空次数从 3 次/步降到 0 次/步"。这正好印证：
**真正的收益只能来自减少排空次数**，而这需要多缓冲 —— 让"norm 写槽 B"与
"GEMM 读槽 A"重叠后，每步仍只需一次同步（而不是三次），且这次同步覆盖的是
一个可重叠窗口。多缓冲不是"顺便优化"，而是这条 30% 的唯一正确实现路径。

> 2026-11-13 复核：这条推断只在 K85 之前成立。blocked 累加器（K85）与
> blocked staging（K84）已经把 `full` 降到当时 `minimal` 的水平，今天再开
> `minimal` 只剩 1–2%（§5ter.5b）。多缓冲实现之后同样无收益（§5ter）。

## 5ter. 多缓冲实现与实测（2026-11-13）：当前瓶颈下无收益

实现了 `T.Pipelined(num_stages>=2)` 的 staging 多槽轮转（K86）。**开关就是
kernel 自己写的 `num_stages`**：`num_stages=1` 保持单槽，`num_stages=N`（N≥2）
分配 N 槽并轮转，没有环境变量。实测在当前瓶颈下**没有收益**（§5ter.4），
本节记录实现形态、示意图和原因，避免重复投入。

### 5ter.1 实现位置与形态

改的是 **emitter**（`tilelang/tsingmicro/emit/emitter.py`），不是 `xta`
pass：`xta` 方言没有任何循环构造（13 个 op 里没有 `scf.for`，`TileBuilder`
也没有建环接口），K 循环在发射阶段就被展开。因此多缓冲只能在还有循环结构
的 emitter 里做：

- `_plan_pipeline` 读 `T.Pipelined` 在 TIR 循环上的 `num_stages`
  annotation；循环体必须是「若干 `tl.tileop.copy` 写 shared staging + 一个
  读这些 staging 的 `tl.tileop.gemm`」，且 staging 缓冲不能在循环外被引用。
- `_collect_allocations` 为每个 staging 缓冲多分配 `num_stages` 份独立 SPM
  buffer（各自 `xta.alloc`，256 B 对齐）。
- `_emit_pipelined` 仍然逐迭代展开，但第 i 步的 copy/gemm 用槽
  `i % stages`；累加器 C 不参与轮转（沿用 K85 的 blocked 常驻）。

`XtaSpmAllocate`/`XtaToTx81`/`InsertBarrier` 与 dialect 均**未改动**。

### 5ter.2 示意图：默认（单槽）每步在做什么

逐步发射的 op 序列（`--xta-spm-allocate --xta-to-tx81
--tx81-insert-barrier`，tile `(256,512,512)`，`block_N>64`）：

```text
rdma4d  DDR A(i) → S_A           ┐
rdma4d  DDR B(i) → S_B           │ DMA 队列
channel_norm S_A → N_A           │ CT 队列（gap op）
channel_norm S_B → N_B           ┘
tx81.barrier                     ← 唯一屏障：排空 worker
tx81.gemm  N_A, N_B, C           ← NE 队列
```

时间线（每步 DMA ≈ 0.247 ms、GEMM ≈ 0.123 ms，2048³ 实测）：

```text
时间 →   │──────── step i ────────│──────── step i+1 ───────│
DMA      ██████████████████████████████████████████████████  (0.247 ms/步)
CT         ██norm██                  ██norm██
             ▐barrier▌                ▐barrier▌
NE                  ██gemm i██                ██gemm i+1██   (0.123 ms/步)
                    ↑ barrier 之后立即发射，与下一步 DMA 并发
```

**GEMM 已经在 DMA 的影子里**，每步耗时由 DMA 决定。实测
`full 1.0431 ms` vs `copy-only 0.9891 ms`（只有 DMA）——差距 5% 就是流水化
能拿到的全部上限；GEMM 单独跑是 0.4913 ms，其中约 90% 已被重叠。

### 5ter.3 示意图：`num_stages=2` 每步在做什么

kernel 里写 `num_stages=2` 后，emitter 把 A/B 的暂存缓冲各分配两份并按步
轮转（`S_A[0]`/`S_A[1]`、`S_B[0]`/`S_B[1]`）。逐步发射的序列变成：

```text
step i                          step i+1
rdma4d  DDR A(i) → S_A[i%2]     rdma4d  DDR A(i+1) → S_A[(i+1)%2]
rdma4d  DDR B(i) → S_B[i%2]     rdma4d  DDR B(i+1) → S_B[(i+1)%2]
channel_norm S_A[i%2] → N_A     channel_norm S_A[(i+1)%2] → N_A   ← N 仍是同一块
channel_norm S_B[i%2] → N_B     channel_norm S_B[(i+1)%2] → N_B   ← N 仍是同一块
tx81.barrier                    tx81.barrier
tx81.gemm  N_A, N_B, C          tx81.gemm  N_A, N_B, C
```

时间线与单槽完全同构，**只有 DMA 的落点变了**：

```text
时间 →   │──────── step i ────────│──────── step i+1 ───────│
DMA      ██████████████████████████████████████████████████  (0.247 ms/步)
         写 S_A[0] S_B[0]           写 S_A[1] S_B[1]         ← 唯一的变化
CT         ██norm██                  ██norm██
           读 S_A[0]→写 N_A           读 S_A[1]→写 N_A      ← 仍写同一块 N
             ▐barrier▌                ▐barrier▌
NE                  ██gemm i██                ██gemm i+1██   (0.123 ms/步)
                    ↑ 读 N_A/N_B，与上一步同一块
```

于是：

```text
想要解除的依赖：DMA(i+1) ──WAR──→ gemm(i)   ← 已解除（DMA 落到了另一个槽）
实际存在的依赖：norm(i+1) ──WAR──→ gemm(i)  ← 没解除：N_A/N_B 只有一份
```

而 `DMA(i+1)` 本来也不等 `gemm(i)`：单槽时暂存缓冲在 barrier 之前就被 `norm(i)`
读完，DMA 覆盖它并不冲突。所以轮转消除的是一个**本来就不是瓶颈**的依赖，
收益为 0。

要真正错开，得把 `channel_norm` 的输出槽 `N_A/N_B` 也做多份。那需要每步
`bm*bk + bk*bn` 的额外 SPM —— 最优 tile `(256,512,512)` 光双份 staging 就已
超容量（2614400 > arena 上限，编译期拒绝），而 GEMM 本来也只有 DMA 的一半
时长（§5ter.4），即使错开也拿不到收益。

### 5ter.3b 为什么这张图里没有 prologue / steady / epilogue

**因为当前实现不是「软件流水调度」，只是「多缓冲」。** op 的发射顺序和单槽
完全一样，变的只有 DMA 的落点。对照 Triton `MKPipelinePass` 真正的三段式：

```text
Triton 的三段式（把下一段的 load 提到本段 compute 之前发射）

prologue   │ load(0)
           │
steady i   │ load(i+1) ─────────┐         ← 先发射下一段搬运
           │ wait(load i)        │         ← 只等本段
           │ compute(i)          │         ← 与 load(i+1) 并发
           │                    ◀┘
           │
epilogue   │ compute(n-1)
```

```text
TX81 当前实现（num_stages=2，只有槽轮转，没有提前发射）

每一步 │ load(i) → norm(i) → ▐barrier▌ → gemm(i) → load(i+1) → …
       │                        ↑
       │              与单槽时一模一样，只是 load(i) 落到 S_A[i%2]
```

**为什么不做三段式**：TX81 唯一的等待原语是 `__Barrier() = RcsWaitfinish()`，
它排空**整个 worker**。如果照 Triton 那样把 `load(i+1)` 提到 barrier 之前，
这个 barrier 就会连 `load(i+1)` 一起等：

```text
若强行提前发射：
  load(i) → norm(i) → load(i+1) → ▐barrier▌ → gemm(i)
                                   ↑ 等了 load(i+1)，gemm(i) 被推迟
  结果：把 DMA(i+1) 串到 gemm(i) 前面，严格变慢
```

所以在这个运行时上「提前发射 + 等待本段」无法表达——没有「只等某一段数据」
的原语。这一点在固件与 intrinsic 源码里逐条核过，见 §5ter.3c。能表达的只有
**同序发射 + 不同的落点**，也就是当前实现。这也是它拿不到收益的结构性原因：
没有三段式，就没有「搬运藏在计算后面」的调度，只剩下一个已经由硬件队列自动
完成的重叠。

### 5ter.3c 等待原语核查（tx81-intrisic / tx81_kcore 源码）

结论：**没有「等某个 SPM 区间就绪」的可编程原语**。全部候选及其不可用原因：

| 候选 | 定义位置 | 能等什么 | 为什么不够 |
| --- | --- | --- | --- |
| `RcsWaitfinish()` | `instr_rcs1/src/instr_adapter.c:3169` | 整个 worker 空闲（`GR_CSR_CONTROL_ADDR` bit 8 = TASK_DONE） | 全排空，就是当前 barrier 的开销来源 |
| `RcsWaitfinish_bywork(w)` | 同文件 :3147 | 某个 worker 窗口的 TASK_DONE | `get_ncc_reg(w, …)` 选的是 `NCC_ADDR + (w%3)<<20` 寄存器窗口，不是队列；本后端只用 worker 0 |
| `RcsGetCsrIbcounter()` | 同文件 :3164 | 指令 buffer 剩余条数（bit 0~7） | 只是计数，无指令/地址语义；全仓库零调用 |
| `pmu_check_engine_status(type, …)` | `tx81_kcore/.../src/pmu/pmu.c:212` | 某类引擎 cycle 计数不再变化 | 需 `SCT_NCC_PMU_EN` 置位（仅 host profiling TLV 打开）；启发式停转判定；粒度是整类引擎 |
| 硬件依赖检测（`serial_mode=0`） | `instr_rcs1/include/instr_def.h:596` | 自动串行化有地址冲突的指令 | 不可编程：无法表达"等这块 buffer 写完再发射" |
| 固件 mailbox / DTE wait | `stream_rt.c`、`direct_dte_wait_done`、`csi_kernel_sem_wait` | 跨 tile 事件 / DTE 搬运 / RT-Thread 信号量 | 都不在 tile 内 SPM 依赖范畴 |

几个关键事实：

- `NCC_CSR.ib_status` 的位定义（`instr_def.h:908`）是
  `[7:0] IB_COUNTER`（指令 buffer 剩余指令数）+ `[8] TASK_DONE`，没有 per-queue
  或 per-address 的完成位。
- `serial_mode` 的注释明确写了并行模式的行为：「指令按类型进独立 queue，检测
  依赖乱序发射」。**这正是 `full ≈ copy-only`（GEMM 已叠在 DMA 后面）的来源**
  ——跨队列地址依赖由硬件自动处理，但它只保证正确性，不提供可编程等待。
- 固件里的 `init_helper_data(1)`（设置串行模式）**被注释掉了**
  （`main_kcore.c:398`），所以运行时用的是硬件默认（并行模式）。
- `pmu_wait_finish` / `pmu_check_engine_status` 确实通过 `RTM_EXPORT` 暴露给
  算子，但 `pmu.c:214` 开头就是 `if (PMU_NCC_GET_U32(SCT_NCC_PMU_EN) == 0)
  return 0;`，普通运行下直接返回 0；唯一调用方是
  `test/ci_test/codegen/config/profiling_test.h`。

因此 Triton 式 `wait(load i) → compute(i)` 在这里无法落地；如果要真正的三段式
流水，前置条件是厂商提供一个可寻址的完成信号（per-instruction 或 per-range），
或者允许把 `__Barrier` 换成「等到某一批指令完成」。

### 5ter.3d 对照：GPU 上三段式靠什么原语

GPU 的异步搬运本来就配了**按段/按槽的等待原语**，三段式才成立。

**Ampere（SM 8.0）：`cp.async` + 计数式等待**

```cuda
cp.async.ca.shared.global [smem[i%2]], [gmem + i*BK], 16;  // 异步搬运
cp.async.commit_group;                                     // 提交成一组
...
cp.async.wait_group 1;   // ★ 只保证最新 1 组还在途，更早的都已完成
mma(...);                                                  // compute(i)
```

三段式因此可以直接写：

```text
prologue : async_copy(0); commit;
steady i : async_copy(i+1); commit; wait_group 1; mma(i);
epilogue : mma(n-1);
```

**Hopper（SM 9.0）：TMA + 每槽一个 mbarrier**

```cuda
mbarrier.init(&bar[i%2], ...);                    // 每个槽一个屏障对象
cp.async.bulk.tensor.2d.shared::cluster.global
    [smem[i%2]], [map, coords], &bar[i%2];        // TMA 完成自动 arrive
mbarrier.try_wait.parity(&bar[i%2], phase);       // ★ 只等这一槽
```

粒度从"组"细化到"槽"，producer/consumer 甚至可以分给不同 warpgroup。

| 能力 | GPU | TX81 |
| --- | --- | --- |
| 异步搬运 | `cp.async` / TMA | ✅ `rdma4d` |
| 等到"比我新 N 组"之外全部完成 | ✅ `cp.async.wait_group N` | ❌ 无 |
| 每槽独立的完成对象 | ✅ `mbarrier` | ❌ 无 |
| 等待粒度 | 组 / 槽 / named barrier（CTA 内，十几周期） | 整个 worker（`RcsWaitfinish`，轮询寄存器 + 全引擎排空） |
| 能否"提前发射下一段" | ✅ 能只等本段 | ❌ 提前发射会被下次 barrier 一起等掉 |

差别不在"有没有异步"，而在**等待的粒度**：GPU 的 `wait_group 1` /
`mbarrier[slot]` 让"等第 i 段"与"第 i+1 段还在飞"**同时成立**，这正是三段式
的定义；TX81 只有"等所有"，所以"等第 i 段"必然顺带等掉第 i+1 段。

Triton 在 `TRITON_PIPELINE=1` 下选择完全不插显式等待，把顺序交给 NCC 的地址
依赖检测（§5ter.3c）；默认路径则用同步 gather-scatter（§5ter.3e）。两种情况下
软件都无法表达"只等这一块"，也就无法把搬运调度到计算后面——实测三段式的收益
同样是 0（§5ter.3e），`full ≈ copy-only` 就是它的表现。

### 5ter.3e 对照实测：Triton 的三段式在 TX81 上真的跑起来了，收益仍为 0

2026-11-13 用 `dev_dbg/pipeline/probe_triton_pipeline.py` 直接测了 Triton 后端
（`triton_tx81_v3.6`，设备 24，f16）。

**开关不止 `num_stages`。** `third_party/tsingmicro/backend/compiler.py:212`：

```python
pipeline_enabled = pipeline_flag is not None and os.getenv("TRITON_PIPELINE", "0") == "1"
GATHER_SCATTER_ASYNC_ENABLE = pipeline_enabled
```

即 `num_stages>1` 只是必要条件，还要 `TRITON_PIPELINE=1`；而这个开关**同时**
把 gather-scatter 从同步入口切成异步入口。默认路径的 gather-scatter 是同步的
（CRT 内部 `RcsWaitfinish`），等价于 TileLang 的 gap barrier，只是 TXIR 里
看不到 barrier 这条指令。

**打开流水后的 IR**（`TRITON_PIPELINE=1`、`num_stages=2`、512³、tile 128³）：

```text
%alloc_0 = memref.alloc() : memref<2x128x128xf16>      ← A 两槽
%alloc_1 = memref.alloc() : memref<2x128x128xf16>      ← B 两槽
scf.if   { copy A(0), B(0) → slot 0 }                  ← prologue
scf.for i=1..N {
  copy A(i), B(i) → slot insertIdx                     ← 下一段先发射
  subview slot extractIdx → transpose(norm) → mk.dot   ← 本段计算
  yield insertIdx^=1, extractIdx^=1                    ← num_stages=2 用 xori 翻转
}
scf.if   { 最后一槽 → norm → mk.dot }                   ← epilogue
```

TXIR 的 steady 循环正是 §5ter.3b 画的三段式顺序（`tx.rdma` ×2 →
`tx.gatherscatter` ×2 → `tx.gemm`，下一段的搬运在本段计算之前），且全函数
**0 条 barrier**。它依赖的正是 `MKPipelinePass.cpp:1691` 注释掉 post-prologue
barrier 的那套假设：正确性完全交给 NCC 的地址依赖检测（§5bis.2 的 16 条历史
窗口）。

**实测**（2048³，同一 kernel，只切 `TRITON_PIPELINE` 与 `num_stages`）：

| tile | 流水关 s=1 | 流水关 s=2 | 流水开 s=1 | 流水开 s=2 |
| --- | --- | --- | --- | --- |
| (128,128,128) | 4.6098 | 4.6244 | 4.6227 | 4.6400 |
| (256,256,256) | 1.6433 | 1.6435 | 1.6511 | 1.6524 |

流水关时 stages=1/2 编译出的二进制除 `tt.num_stages` 属性外完全相同（已 dump
比对），所以这两列本来就不该有差别。**结论：三段式在 TX81 上可表达、可正确
运行，但没有收益。**

所以「TileLang 不能镜像 Triton」应拆成两条具体差异，而不是「硬件表达不了」：

1. **语义模型**：TileLang 的 `InsertBarrier` 把异步 gather-scatter 记为 gap
   危险（K64），必须在下一个数据 op 前插全排空；Triton 的 `MKPipelinePass`
   不建模这个危险，直接把正确性押在 NCC 窗口上。
2. **默认行为**：Triton 默认并不比 TileLang 激进——它默认同步 gather-scatter，
   每步照样一次全排空，只是藏在 CRT 里；激进的是非默认的 `TRITON_PIPELINE=1`。

### 5ter.4 更根本的原因：DMA 比 GEMM 慢 2–3 倍

流水收益的前提是「计算段长于搬运段」。实测（f16，设备 24，冷缓存）：

| shape / tile | full | copy-only（纯 DMA） | gemm-only | 可优化上限 |
| --- | --- | --- | --- | --- |
| 2048³ (256,512,512) | 1.0431 | 0.9891 | 0.4913 | 5.2% |
| 2048³ (256,512,256) | 1.0526 | 1.0148 | 0.4871 | 3.6% |
| 2048³ (128,128,128) | 3.5616 | 3.1790 | 0.9097 | 10.7% |
| 4096³ (256,512,512) | 6.9352 | 6.8661 | 2.4455 | **1.0%** |
| 2048³ (128,64,64)（无 norm） | 9.8226 | 9.4360 | 0.7606 | 3.9% |

搬运已经贴住带宽天花板：2048³ tile `(256,512,512)` 每步搬 768 KB × 4 步 ×
32 block = 98 MB / 0.989 ms ≈ **94 GB/s**，而整行连续读的实测上限是
**118 GB/s**（`dev_dbg/pipeline/probe_read_bw.py`）。也就是说即使完美重叠，
总量也不会变——瓶颈是字节数，不是重叠度。

### 5ter.5 `num_stages=2/3` 实测

| tile | stages=1 | stages=2 | stages=3 |
| --- | --- | --- | --- |
| 2048³ (256,512,256) | 1.0547 | 1.0597 | — |
| 2048³ (128,128,128) | 3.5616 | 3.4158（-4.1%） | — |
| 2048³ (128,64,64) | 9.8226 | 9.7881 | 9.7758 |
| 2048³ (256,512,512) | 1.0128 | 2 槽：编译期 SPM 超限 | — |

只有 `(128,128,128)` 拿到 4%（该档 DMA/GEMM 比例最接近，且 tile 小到能放下
两槽），但它本身就是最慢的配置（4.8 TF/s，比最优 tile 慢 3.4×）。

> 2026-11-17 复核：`(256,512,512)` 的「2 槽 SPM 超限」是 K88 之前的结论。
> 累加器单份化省掉 512 KiB 常驻区之后，该 tile 的 2/3/4/5 槽都能编译
> （§9.6），性能数字未重测。

### 5ter.5b 复核：`minimal` 的 30% 已被 K84/K85 吸收（2026-11-13）

§5bis.1 的 30% 是 K85 之前的数字。同样在 2048³、tile `(256,512,128)` 上重测
（`TSM_ASYNC_GATHER_SCATTER=1`，设备 24）：

| tile | full s=1 | full s=2 | minimal s=1 | minimal s=2 |
| --- | --- | --- | --- | --- |
| (256,512,128) | 1.1972 | 1.2054 | 1.1849 | 1.1774 |
| (256,512,512) | 1.0090 | SPM 超限 | 0.9897 | SPM 超限 |

`full` 从 1.5648 降到 1.1972，正好落在当时 `minimal` 的 1.1896 上——barrier
串行掉的那部分已经被 blocked 累加器（K85）和 blocked staging（K84）结构性
消除。今天再开 `minimal` 只剩 1–2%，多槽在 `minimal` 之上只再加 0.6%，而
最优 tile 放不下两槽。

因此「先去掉 barrier，pipeline 才能拿收益」这条路径的剩余空间是 1–2%，且
正确性依赖未文档化的 16 条窗口（§5bis.2），不值得作为生产默认。

### 5ter.6 结论

1. **多缓冲在 emitter 层已经做通**，由 kernel 的 `num_stages` 直接控制
   （`num_stages=1` 单槽，`>=2` 多槽轮转），没有环境变量。注意它是
   **多缓冲，不是三段式软件流水**（§5ter.3b）：唯一等待原语会排空整个
   worker，无法只等本段，所以「提前发射下一段」不可表达。Triton 能在
   TX81 上跑三段式，是因为它干脆不等待（`TRITON_PIPELINE=1` 同时把
   gather-scatter 切成异步），收益同样为 0（§5ter.3e）。
2. 无收益的直接原因：轮转的是暂存槽，GEMM 读的 `channel_norm` 输出槽仍是
   单份，真正的 WAR 没被解除。
3. 根本原因：这一步是 **DDR 带宽受限**（94/118 GB/s），GEMM 只有 DMA 的
   一半长度，早已藏在 DMA 影子里，理论上限只有 1–5%。
4. **不需要给 `xta` 引入循环构造**：它改变不了搬运字节数，也改变不了
   GEMM/DMA 的时间比；唯一价值是减少展开后的代码体积。
5. 真正的杠杆是**减少搬运字节**（更大 tile / 更好的块间复用，受 SPM 限制）
   或**提高 DMA 效率**（更长的连续行：整行连续 118 GB/s vs 1 KB 跨步行
   94 GB/s）。真要重启流水化，前提是先让 GEMM 时间超过 DMA 时间。
6. `minimal`（去掉全部 barrier）今天只剩 1–2%：§5bis.1 的 30% 已被
   K84/K85 结构性吸收（§5ter.5b），且它依赖未文档化的 NCC 窗口，不能
   作为生产默认。

探针：`dev_dbg/pipeline/probe_pipeline_perf.py`（分 stage 计时/正确性）、
`probe_loop_decompose.py`（full/copy/gemm 分解）、`probe_read_bw.py`（带宽
天花板）、`probe_pipeline_barriers.py`（IR 对比）。

## 5quater. 搬运字节与 DMA 效率：探针结果（2026-11-13）

流水线收益被带宽封顶之后，只剩下两条杠杆：少搬字节，或把同样的字节搬得更快。
两个探针分别给出答案。

### 5quater.1 DMA 效率：1 KB 行已经到顶

`dev_dbg/pipeline/probe_dma_rowlen.py`，32 block（2048³ 的 grid）、4 KB stride、
f16，总字节固定：

| 行长 | 256 B | 512 B | 1 KB | 2 KB | 4 KB | 连续 1-D 对照 |
| --- | --- | --- | --- | --- | --- | --- |
| GB/s | 47.1 | 69.8 | **84.6** | 88.9 | 88.8 | 90.0 |

- GEMM 现在两种操作数的行都是 1 KB，已经拿到**同并行度下连续读的 94%**；加到
  2 KB 只再多 5%。
- 之前记录的 118 GB/s 是 128 block（4096³ 的 grid）测出来的。32 block 的上限
  就是 ~90 GB/s，差距来自并行度而不是行长。
- 真正的悬崖在 1 KB 以下：512 B 掉 17%，256 B 掉 44%。**所以 `bk`/`bn` 不能
  让任一操作数的行低于 1 KB**（f16 即 512 元素）。
- stride 也敏感：1 KB 行在 16 KB stride 下只有 71.8 GB/s（-15%），大 N 形状
  的 B 侧会吃到这个损失。

**结论：提高 DMA 效率这条路关闭**，除了"行长 ≥1 KB"这条已经满足的约束。

### 5quater.2 字节：分组复用 B 的收益被 SPM 容量挡住

`bytes = 2·M·N·K·(1/bn + 1/(G·bm))`，2048³ 下 B 是 2/3 的流量（按 M 重读 8 次），
所以杠杆是提高有效 `bm`。`dev_dbg/pipeline/probe_spm_budget.py` 按
`XtaSpmAllocate.cpp` 的 3 MiB 预算枚举可行形状（`probe_dma_rowlen.py` 的带宽
曲线加权）：

| 配置 (bm,bn,bk,G) | 有效 bm | 搬运 | vs 基线 | 预估时间 |
| --- | --- | --- | --- | --- |
| 192,512,512,4 | 768 | 53.3 MiB | 0.56x | 0.556 |
| 256,512,512,2 | 512 | 64.0 MiB | 0.67x | 0.667 |
| 256,512,512,1（基线） | 256 | 96.0 MiB | 1.00x | 1.000 |

`dev_dbg/pipeline/probe_group_m.py` 用语言层直接写了 G=2 原型（G 份 A staging +
G 个累加器共享一份 B），验证结果是**能编译、G=1 正确（1.0108 ms）**，但 G=2
在 `xta-to-tx81` 的 SPM 分配阶段失败：

```text
error: SPM allocation exceeds the per-core capacity:
       the blocked GEMM accumulators need 1048576 bytes above the scratch arena
```

根因是**累加器在 SPM 里占两份**：K85 的链式累加器除了 C 的 memref
（`bm×bn×f32`）之外，还在 SPM 顶部另留一份同尺寸的 blocked 常驻区。G=2 时
两份 C 就是 2 MB，加上 staging 1 MB、c_out 0.25 MB 和 norm scratch 0.75 MB，
直接超过 2.81 MiB 的实际上限（`kSpmCapacityBytes = 2949120`）。

**下一个使能项不是分组本身，而是"让累加器只占一份 SPM"**：如果 blocked 累加器
直接住在 C 的 memref 里（epilogue 就地反变换），G=2 立刻可行，同时
`(512,512,512)` 单 tile 也会从"超限"变成可行——那是同样的 64 MiB / -33%。
在这之前，任何 `bm` 超过 256 或 `G>1` 的形状都会被 SPM 拒绝。

### 5quater.3 累加器单份化（K88）：G=2 实测 -20%

**实现**（`emitter.py` + `XtaSpmAllocate.cpp` + `XtaToTx81.cpp`）：链式累加器
不再"行主序 C + SPM 顶部常驻 blocked 区"两份，而是让引擎直接写进 kernel 的
C buffer：

1. emitter 识别可单份化的累加器：C 的 channel 必须大于一个引擎块（64；
   否则引擎按行主序消费，转换反而会读错），循环前有且仅有一次 `fill`，
   循环后唯一的消费者是一个元素级 store，且该 store 只读 C、索引与输出
   恒等（转置/广播会破坏 blocked 顺序，不启用）。
2. `xta.alloc` 把 C 标成 `channel_blocked`；gemm 的 `c_prime` / `c_drain`
   都关掉，引擎原地累加。
3. epilogue 先算进一个 temp，再用 `xta.copy {layout = channel_blocked}`
   一次性转回行主序；lowering 把这条 copy 降成 `tx81.dechannel_norm`。
4. allocator 对 blocked-dst 的 gemm 直接取该 buffer 自己的
   `allocation.offset`，不再保留常驻区。

开关：`TSM_SINGLE_REGION_ACCUM=0` 退回旧行为（A/B 用）。

**实测**（设备 24，f16，tile `(256,512,512)`，`dev_dbg/pipeline/probe_group_m.py`）：

| shape | G=1 | G=2 | 变化 |
| --- | --- | --- | --- |
| 2048³ | 0.9933–1.0093 ms | 0.8036–0.8074 ms | **-19~20%** |
| 4096³ | 6.95 ms | 5.47 ms | **-21%** |
| 1024³ | 0.2838 ms | 0.3424 ms | +21%（grid 4→2，并行度不够） |
| 2048×512×2048 | 0.4069 ms | 0.4688 ms | +15%（grid 8→4） |

正确性：4096³ 的 G=1 / G=2 输出与 `torch.mm` 逐元素完全一致（max diff 0）。
G=1 本身也有 1–2% 的小幅收益：C 的 prime `channel_norm` 被去掉了（kernel 的
fill 已经在 blocked 顺序下清零）。

**注意**：分组只有在 grid 仍然足够大时才划算。1024³ 和 N=512 的形状把
grid 从 4/8 降到 2/4，带宽塌陷，反而更慢。所以 G 应当由 kernel 按形状选择，
而不是无条件开启。

## 6. 实施顺序（按实验结果更新）

1. ~~验证 gap barrier 是否必需~~ → **已完成，结论是必需**（§5.1）。不要
   再尝试删除它们；`TSM_BARRIER_MODE` 只保留为诊断开关。
2. ~~缩小 tile 以避免 channel norm~~ → **已完成，代价 5.4×，不可行**（§5.2）。
3. ~~**多缓冲本体**（§4 的 P0 #1–#3）~~ → **已实现并实测：无收益**
   （§5ter）。轮转的暂存槽不是真正的依赖点（GEMM 读的是单份
   `channel_norm` 输出槽），且该循环本来就是 DDR 带宽受限。先把精力放在
   减少搬运字节上。
4. **随后：累加器跨 K 循环保持 blocked 布局**（§4 的 P1 #5）。它直接省掉
   每步一次 `dechannel C` 和一条 producer-sync，且不改同步语义。
5. fill 提升与 LICM（P1 #6）、`num_stages=3`（P2 #7）按 profile 决定。

## 7. 风险

**已发现一个独立缺陷**：tile `(256,512,512)` 在 512³ 上，即使用 `full`
barrier 策略也是错的（5/5 次失败，从第 256 行起的整个 M 块全错，首行正确），
与 barrier 无关。2048³/4096³ 用同一 tile 却通过，所以更像是"tile 覆盖整个
矩阵 + 动态起始下标"组合下的拷贝/偏移问题（同 `copy_region` 的整块分支相关）。
需要单独定位，暂不要把该 tile 当作可用配置。

- **正确性风险集中在同步**：去掉 barrier 后若依赖不成立，表现为偶发错值
  而不是崩溃，定位成本高。建议先用"仅去掉全 barrier、保留 gap barrier"
  的最小改动做 A/B。
- **SPM 容量**：`N-1` 份 staging 缓冲；当前大 tile（256x512）单份已 256 KB
  量级，`N=3` 时需重新验证 512³ 及以上的可编译性。
- **槽间距对齐**：不补齐 256 B 会出现只在特定 tile 尺寸下复现的错值
  （Triton 注释记录了 8x8xf16 的案例）。
- **与 barrier pass 的交互**：`InsertBarrier` 的 `gap-alias-sync`
  （T5.1/T5.2 的 scratch 别名）假定"顺序执行 + 排空"。流水化后同一 SPM
  地址可能被不同槽复用，别名规则需要重新审视。
- **展开 vs 循环**：保留循环会让 emitter 的静态下标求值（`_loop_consts`）
  失效，`xta.copy_region` 的偏移需要变成真正的运行时值——目前的
  `index_linear` 已能表达 `program_id × const + const`，但需扩展到
  循环变量。

## 8. 代码锚点

- 现状：`tilelang/tsingmicro/emit/emitter.py:936`（`_emit_for` 展开与
  K86 轮转分派）、`:354`（`_plan_pipeline`）、`:377`（`_pipeline_plan`）、
  `:439`（`_pipeline_stages`）、`:498`（`_emit_pipelined`）、
  `:328`（每槽 `xta.alloc`）、
  `tilelang/tsingmicro/lib/Conversion/XtaToTx81/XtaSpmAllocate.cpp`
  （按 first-use/last-use 给槽分配地址）、
  `tilelang/tsingmicro/lib/Transforms/InsertBarrier.cpp`
  （barrier 规则）、`tilelang/tsingmicro/crt/lib/Tx81/barrier.c:5`
  （`__Barrier` = `RcsWaitfinish`）。
- 语义：`tx81-intrisic/instr_rcs1/src/instr_adapter.c:3169`
  （`RcsWaitfinish` 轮询实现）。
- 参考实现：`triton_tx81_v3.6/third_party/tsingmicro/lib/Conversion/MKPipeline/MKPipelinePass.cpp`
  （`PipelineRewriter` :1059、多槽分配 :1186、prologue :1601、kernel loop
  :1712、barrier 说明 :1691、bank 推进 :343、fill 提升 :1435）与
  `include/magic-kernel/Conversion/MKPipeline/Passes.td`（选项）。
- 基线数据：`tsm_mlir_tx81_gemm_perf.md`；探针
  `dev_dbg/gemm/probe_tiled_gemm.py`。

## 9. `num_stages=2/3` 的完整现状（2026-11-17 复核）

本节回答“TileLang 当前如何支持 `num_stages=2/3`”这个问题本身：先划清两条
完全不同的实现路径，再给出 TX81 的生效条件、实测触发矩阵和仍然存在的坑。
性能结论仍以 §5ter 为准（无收益），本节补充的是**机制与边界**。

### 9.1 两条路径：通用后端 vs TX81

`T.Pipelined(n, num_stages=N)` 在 TIR 层面只是一个带注解的 serial `For`
（`src/ir.cc:125` 的 `PipelinedFor`，写 `num_stages`，可选
`tl_pipeline_stage` / `tl_pipeline_order`）。谁消费这个注解，取决于后端
pipeline：

| 后端 | `PipelinePlanning` + `InjectSoftwarePipeline` | 实际效果 |
| --- | --- | --- |
| CUDA | 是（`tilelang/cuda/pipeline.py:129-130`） | 三段式 + 多版本 buffer + `cp.async` / TMA |
| ROCm / Metal / WebGPU | 是（各自 `pipeline.py`） | 同上；ROCm 非 gfx950 会剥掉注解退化为串行 |
| CPU | 否 | `num_stages` 无消费者 |
| Ascend | 否 | 走自己的 Z3 自动调度与 `T.Stage`，`num_stages` 只是 buffer-version 上界 |
| **TX81** | **否**（`tilelang/tsingmicro/pipeline.py:18` 只做 `BindTarget` + 标 device kernel） | **emitter 的多槽轮转（K86）** |

所以“TileLang 支持 `num_stages=2/3`”这句话在 TX81 上必须打折扣：注解被保留
下来，但**不是**上游那套软件流水，而是 emit 阶段的多缓冲。

### 9.2 上游（CUDA 系）的 `num_stages=2/3` 在做什么

1. `PipelinePlanning`（`src/transform/pipeline_planning.cc:1081` 起）把
   `num_stages` 展开成每条语句的 `software_pipeline_stage/order`：copy 落到
   stage 0，compute 落到 stage N，并写 `tl_pipelined_num_stages`。显式
   `stage`/`order` 走另一条分支（`tl_pipeline_stage/order`），不再需要
   `num_stages`。
2. `InjectSoftwarePipeline`（`src/transform/inject_pipeline.cc:1185`
   `PipelineRewriter`）做三件事：
   - 按 use-def 距离算版本数（`ComputeBufferVersions`，:1478），把 alloc
     首维改成 `num_versions`（`RewriteAllocBuffer`）；
   - 生成 prologue / steady body / epilogue（:1246-1256，跨度 `max_stage_`）；
   - CUDA 侧把 async copy 编成 `ptx_commit_group` / `ptx_wait_group N`
     （retain = `num_stages - 1`，`PipelinedRetainGroups` :1760），TMA 路径
     生成分槽 mbarrier 与 parity（:576 起），barrier buffer 也按 stage 数
     多版本化。
3. 因此 `num_stages=2/3` 的语义是“搬运提前发射 + 只等本段”，等待粒度是
   组（`wait_group N`）或槽（mbarrier）。

### 9.3 TX81 的 K86 多缓冲：实现位置与开关

全部在 `tilelang/tsingmicro/emit/emitter.py`：

- `_plan_pipeline`（:354）遍历 TIR，`_pipeline_plan`（:377）判定一个循环能否
  轮转；
- `_collect_allocations`（:328）为每个被轮转的 staging buffer 再分配
  `num_stages - 1` 份独立 `xta.alloc`（256 B 对齐；命中 K84 blocked staging
  时每槽都用 blocked layout）；
- `_emit_pipelined`（:498）仍然逐迭代展开，但第 i 步的 copy/gemm 使用槽
  `i % stages`；累加器不参与轮转，沿用 K85/K88 的常驻 blocked 累加器；
- `_emit_for`（:936）在展开之前先查 `_pipeline_plans`，命中就走
  `_emit_pipelined`，否则走普通展开。

**开关只有 kernel 自己写的 `num_stages`，没有环境变量**（K86 提交说明与
§5ter.6 都明确）。`num_stages=0/1` 或不写，等价于单槽。

### 9.4 生效条件（实测）

`_pipeline_plan` 要求下面全部成立，否则**静默退回单槽**：

1. 循环注解里 `num_stages >= 2`；
2. 静态 extent 且 `2 <= extent <= 1024`（`_MAX_UNROLL`），槽数取
   `min(num_stages, extent)`；
3. 循环体展平后**只能**是「若干 `tl.tileop.copy` 写入 shared staging」+
   「**恰好一个** `tl.tileop.gemm`」，且 staging 集合是 GEMM 两个操作数的
   子集、各 dst 互不相同；
4. staging buffer 不能在循环外被引用（`_region_refs` 计数比对）。

`dev_dbg/pipeline/probe_pipeline_trigger.py` 与
`dev_dbg/pipeline/probe_pipeline_eligibility.py` 的输出（512³、tile
128³、f16，统计 `memref<128x128xf16>` 的 `xta.alloc` 条数）：

| kernel 写法 | s=1 | s=2 | s=3 |
| --- | --- | --- | --- |
| `T.Pipelined(4, num_stages=2/3)` | 2 | 4 | 6 |
| `T.Pipelined(4)` / `num_stages=0` / `=1` | 2 | — | — |
| `T.Pipelined(4, num_stages=6)`（extent 4） | — | — | 8（= 4 槽，按 extent 截断） |
| `T.Pipelined(1, num_stages=3)` | 2 | — | — |
| `T.serial(annotations={"num_stages": 2})` | — | 4 | — |
| `T.serial(annotations={"software_pipeline_*"})` | 2 | — | — |
| `T.Pipelined(stage=[0,0,1], order=[0,1,2])` | 2 | — | — |
| `T.Pipelined(num_stages=2, stage=..., order=...)` | — | 4 | — |

循环体形状的影响（同一 kernel，只改 body）：

| body | s=1 | s=2 | s=3 |
| --- | --- | --- | --- |
| 两条 copy + 一个 gemm | 2 | 4 | 6 |
| gemm 后加一条 `T.Parallel` 逐元素 | 2 | 2 | 2 |
| 两个 gemm | 2 | 2 | 2 |
| 多一条写入第三个 shared 的 copy | 3 | 3 | 3 |
| 循环后还读 staging | 2 | 2 | 2 |

两点直接结论：

- **手工 schedule（`stage` / `order`、裸 `software_pipeline_*`）在 TX81 上
  没有消费者**，因为那两个注解由 `PipelinePlanning` 翻译，而 TX81 不跑它。
  同时给 `num_stages` 和 `stage/order` 时只有 `num_stages` 生效。
- 只要 body 不是那个窄形状（flash-attention 式的 copy+gemm+softmax 就是
  典型反例），`num_stages >= 2` 会被**悄悄忽略**，没有任何 warning。

### 9.5 为什么仍然没有收益（IR 证据）

`dev_dbg/pipeline/probe_pipeline_barriers.py` 与
`dev_dbg/pipeline/probe_pipeline_spm_budget.py` 在 2048³、tile
`(256,512,512)` 上对比 s=1/2/3：

```text
s=1  A 槽 0x0 0x40000 …   norm 输出 0x148000 / 0x1cc000
s=2  A 槽 0x0 0x40000 0x80000 0x100000   norm 输出 0x148000 / 0x1cc000（不变）
s=3  同 s=2（多出来的槽被分配器按生命周期叠掉，见 §9.6）
```

也就是说：

- **只有 DMA 落点在轮转**，`channel_norm` 的输出槽（GEMM 真正读的那一份）
  始终是同一块地址；
- `tx81.barrier` 条数在 s=1/2/3 下完全相同（`(256,512,128)` 17 条、
  `(256,512,512)` 5 条），发射顺序没变，`InsertBarrier` 看到的依赖也没变。

被解除的是一个本来就非瓶颈的 WAR（下一次 DMA 覆写 staging），而真实存在的
WAR（`norm(i+1)` 覆写 `norm(i)` 的输出）仍在。这与 §5ter.3b/§5ter.6 的结论
一致，也解释了 §5ter.5 的测量结果（除最小 tile 的 4% 外全部为噪声级）。

### 9.5b 「下一槽的加载与当前槽的计算并行，不需要 barrier」成立吗

成立，而且**当前发射已经这样做了**。用 `xta-to-tx81` + barrier pass 的输出
按操作顺序列出（2048³、tile `(256,512,512)`、f16，s=1 与 s=2 完全相同）：

```text
memset | rdma4d rdma4d channel_norm channel_norm | ‖barrier‖ | gemm
       | rdma4d rdma4d channel_norm channel_norm | ‖barrier‖ | gemm
       | ... ×4                                            | dechannel | ‖barrier‖ | wdma4d
```

关键点是 **`gemm(i)` 与下一步的 `rdma4d(i+1)` 之间没有 barrier**：

- 展开后的程序序里，下一步的 DMA 紧跟在本步 GEMM 之后发射，两者都在飞，
  DMA 落的是资源不相交的地址（s≥2）或 norm 已经读完的 staging（s=1），
  依赖由硬件 NCC 的跨队列地址检测解析——正是「不需要 barrier」的那条路径；
- 每一步剩下的那条 barrier 位于 `channel_norm(i) → gemm(i)`，是 **同一迭代
  内**的 RAW（GEMM 读 norm 的输出），不是「下一槽加载 vs 当前槽计算」这条边。

而且「非 gap 数据 op 的 SPM 依赖交给 NCC」本来就是 `InsertBarrier` 的默认
设计：只有 gap op（`channel_norm` / `dechannel_norm` / `gatherscatter`）、
CPU 访问（`cpu-sync`）和 DDR RAW（`ddr-sync`）三类会插 barrier
（`tilelang/tsingmicro/lib/Transforms/InsertBarrier.cpp:142/172/191`），
`rdma4d` / `wdma4d` / `gemm` 之间的地址冲突一律不插。
所以这一步不是「编译器保守」，而是**它已经信任 NCC 了**；剩下的 barrier
只针对 gap 语义。

这条 barrier 之所以必须存在，与槽位无关：`__ChannelNorm` 内部 4 处
gather-scatter 全是异步且不等待（K64，CRT 里 `RcsWaitfinish()` 被注释掉），
而运行时没有「只等这一段」的原语（§5ter.3c），所以编译器只能用全排空。
把它去掉就是 `TSM_BARRIER_MODE=skip-norm-gemm`（只删这一条：5 → 1 条
barrier）或 `minimal`（全删：0 条，正确性押在 NCC 的 16 条地址历史窗口上）。
2026-11-13 的实测：`skip-norm-gemm` 在 2048³ `(256,512,128)` 上只快 0.9%，
`minimal` 在今天（K84/K85 之后）只剩 1–2%（§5bis.1、§5ter.5b），且不能作为
生产默认（§5bis.2）。

同一序列还说明为什么加槽没有收益：**s=1 时下一槽的加载本来就已经和本步
计算并发**——`DMA(i+1)` 是在 `barrier(i)`（位于 `gemm(i)` 之前）之后才发射
的，那时 `norm(i)` 已被排空；而 `gemm(i)` 读的是 norm 输出而不是 staging，
所以覆写 staging 对它不构成 WAR。于是 s=2 的「第二个槽」解除的是一条 s=1
下本就不存在的依赖，这正是 `full ≈ copy-only`（1.0431 vs 0.9891 ms）的表现。

反过来说，想再拿到重叠空间只剩两个前提，都不在「加槽」这条路上：

1. 让 NCC 承担 `norm → gemm` 的排序（`minimal`），今日上限 1–2%；
2. 让 GEMM 时间超过 DMA 时间（§5ter.4），使「搬运藏在计算后」真正有可藏
   的东西。

### 9.6 SPM 预算复核（K88 之后）

`kSpmAllocatableBytes = 3 MiB − 2×0x10000 − 0x10000 = 2949120`
（`tilelang/tsingmicro/include/tx81/Analysis/SpmAccess.h:28-36`）。每槽是一整
份 `bm×bk` / `bk×bn` 的 f16 数据，所以槽数直接吃容量。2048³、f16：

| tile | s=1 | s=2 | s=3 | barrier 条数 |
| --- | --- | --- | --- | --- |
| (128,128,128) | ok | ok | ok | 17 |
| (256,512,128) | ok | ok | ok | 17 |
| (256,512,256) | ok | ok | ok | 9 |
| (256,512,512) | ok | ok | ok | 5 |
| (512,512,512) | REJECT | REJECT | REJECT | — |

`(512,512,512)` 的失败与 stage 数无关，是 GEMM 自身的 B scratch
（3145728 B > 2949120）超限。`(256,512,512)` 在 s=4/5 也能编译。

**这与 §5ter.5 表格里“`(256,512,512)` 2 槽编译期 SPM 超限”矛盾**：那条是
K88 之前的结论，累加器单份化省掉 512 KiB 常驻区之后该 tile 已经放得下。
该档的**性能**尚未重测（§9.8）。

另外，分配器是按 first-use/last-use 做 best-fit 复用的
（`XtaSpmAllocate.cpp`），而 TX81 的 kernel 是展开的、程序序里又有全排空
barrier，所以“分配了 N 槽”不等于“物理上有 N 份 buffer”：`(128,128,128)`
在 s=3/s=4 分别看到 3/4 个不同地址，`(256,512,512)` 在 s=3 仍只看到 2 个
不同地址。轮转语义本身不受影响（每步用的句柄仍是第 `i % stages` 个），但
想靠加 stage 数“多占 SPM 以换取重叠”是行不通的。

### 9.7 仍然存在的坑

1. **静默降级**：body 不满足 §9.4 的形状时 `num_stages>=2` 被忽略且无告警。
   若将来要支持 flash-attention 式 body，需要先把这个判定放宽并给出诊断。
2. **手工 schedule 无效**：`stage`/`order`、裸 `software_pipeline_*` 在 TX81
   上没有消费者。想手工调度只能等 `PipelinePlanning` 被引入，或在 emitter
   里自己读 `tl_pipeline_stage/order`。
3. **与 K88 的交互**：K88 让累加器住进 kernel 自己的 C buffer，腾出的 SPM
   让更多 (tile, stages) 可行，但 §5ter.5 的数据和 `tsm_mlir_tx81_gemm_perf.md`
   的部分结论仍停留在 K88 之前。
4. **槽间距对齐**：每个槽是独立 `xta.alloc`，由 emitter 统一给 256 B 对齐
   （`_alignment`，:2376），不依赖“整块 alloc + subview”；这一点与 Triton
   的 `memref<N x T>` + 手动补齐不同，但也意味着槽与槽之间可能夹着别的
   buffer。
5. **正确性覆盖窄**：设备侧只有 `test_pipeline_device`（512³、tile
   `(128,128,128)`、s=3、f16/bf16）覆盖“轮转与单槽结果一致”，大 tile 的
   s=2/3 没有设备用例。
6. **收益前提未变**：这一步是 DDR 带宽受限（§5ter.4，94 GB/s vs 118 GB/s
   上限），只有等 GEMM 时间超过 DMA 时间，多缓冲才可能有用；在那之前加深
   流水只会多吃 SPM。

### 9.8 验证情况（2026-11-17）

已跑（宿主侧，未上设备）：

- `python -m pytest testing/python/tsingmicro/test_tsingmicro_gemm.py -x -q
  -k "pipeline_slots or single_slot or emit_k_loop"` → **5 passed**，
  覆盖 `(slots, stages) = (1,1)/(2,2)/(3,3)`、单槽复用、K85/K88 的
  accumulator 形状；
- 新探针 4 个（均通过 `pre-commit run --files`）：
  `dev_dbg/pipeline/probe_pipeline_stages_edge.py`（num_stages 边界）、
  `probe_pipeline_spm_budget.py`（tile × stages 的 SPM 可行域）、
  `probe_pipeline_eligibility.py`（body 形状的资格表）、
  `probe_pipeline_trigger.py`（哪种循环构造触发轮转）。

**未跑**：所有设备侧用例（`test_pipeline_device`、`test_whole_extent_tile_device`
等）。本环境的 torch 是 `2.11.0+cpu`，没有 `torch.txda`，
`TXDA_VISIBLE_DEVICES` 也未设置。因此本节**没有新增任何性能数字**，§5ter
的测量仍然有效且未被复核；§9.6 推出的“(256,512,512) s=2/3 现在能编译”
也只在 SPM 分配层面验证过，未上板。

### 9.9 探针入口

```bash
python dev_dbg/pipeline/probe_pipeline_trigger.py        # 哪种写法触发轮转
python dev_dbg/pipeline/probe_pipeline_eligibility.py    # body 形状资格表
python dev_dbg/pipeline/probe_pipeline_stages_edge.py    # num_stages 边界
python dev_dbg/pipeline/probe_pipeline_spm_budget.py     # tile × stages 可行域
python dev_dbg/pipeline/probe_pipeline_barriers.py       # s=1/2 的 tx81 IR 对比
```

所有 SPM 可行域探针都只做 `--xta-spm-allocate --xta-to-tx81
--tx81-insert-barrier`，不需要设备。
