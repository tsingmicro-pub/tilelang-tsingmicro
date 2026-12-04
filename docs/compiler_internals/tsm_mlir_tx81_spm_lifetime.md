# TX81 SPM 生命周期与二次紧凑化（设计调研）

在 K88 把累加器从"两份 SPM"降到"一份"之后，SPM 里仍然存在**生命周期不重叠、
却各自占位**的 buffer。本调研设计一个通用的生命周期模型与"二次紧凑化" pass，
把这类空位收回来，替代继续为每个特性加特例。

Last updated: 2026-11-14.

## 1. 目标与非目标

**目标**

1. 用**一个**通用的 SPM 生命周期模型替换现有的一堆特例（scratch arena 的
   "每 op 复用"、`persistentC` 顶部预留、K88 的"累加器就是 C"）。
2. 在不新增任何同步命令的前提下，降低 SPM 高水位，让更大的 tile / 更多的
   分组（`tsm_mlir_tx81_pipeline.md` §5quater）进入可行域。
3. 让"内存复用是否正确"成为**可检查的 IR 不变量**，而不是口头约定。

**非目标**

- 不改变任何 op 的语义，不引入新的等待原语（`tsm_mlir_tx81_barrier_sync.md`
  §5bis 已证明硬件没有更细的等待）。
- 不依赖未文档化的 NCC 16 条依赖窗口。
- 不做寄存器分配式的全局优化；只做"已有同步点之间"的保守复用。

## 2. 现状

### 2.1 pass 顺序与数据流

`tilelang/tsingmicro/codegen.py:62-79`：

```text
--xta-spm-allocate  →  --xta-to-tx81  →  --tx81-insert-barrier  →  --tx81-to-llvm
     定地址               降成 tx81        按地址判 hazard 并插同步        发射 CRT
```

- **allocator** 在 `xta` 层运行：`xta.alloc` 按 256 B 对齐做**最佳适配**
  （2026-11-14 起；此前是首适配）；用一个只有空闲残余的块表，把复用的
  空块按需切开、前缀/后缀各自保留，未用满的部分可以再给后来的 buffer；
  用 `firstUse`/`lastUse`（按 SSA operand 序号）与 `freeAfter` 做粗粒度
  复用；per-op scratch 从 `scratchBase` 起、每个 op 重置游标；链式累加器
  从 SPM 顶部预留（`XtaSpmAllocate.cpp`）。模型与切块细节见
  [`tsm_mlir_tx81_spm_allocator.md`](tsm_mlir_tx81_spm_allocator.md)。
- **lowering** 把每个 SPM 地址写成 `arith.constant(kSpmBase + offset)`
  （`XtaToTx81.cpp:1344-1370`），`xta.alloc` 在此之前被擦除。
- **barrier** 在 `tx81` 层运行：`OpInfo` / `Access{addr,bytes,write}`、
  gap 生产者、`rangesOverlap`、`pendingGapAccesses`
  （`InsertBarrier.cpp:76-95, 540-560`）；当 async group 的区间重叠时插入
  `gap-alias-sync`（`:690-710`）。

### 2.2 现有复用的证据与局限

实测 `(256,512,512)`、2048³ 的布局（`dev_dbg/pipeline/dump_acc_ir.py`）：

```text
offset 0         A staging 256 KiB
offset 262144    B staging 512 KiB
offset 786432    C（blocked，K88 后就地累加）512 KiB
offset 0         c_out 256 KiB      ← 与已死的 A staging 复用（freeAfter 生效）
scratchBase 1310720: a_scratch 256 KiB, b_scratch 512 KiB → 高水位 2097152（2 MiB）
gemm_c_scratch = 786432 = C 自身（K88 后没有顶部常驻区）
```

容量上限 `kSpmCapacityBytes = 2949120`（2.8125 MiB），当前高水位 2 MiB，
**还剩 832 KiB**——注意这是**剩余容量**，不是可回收的空位：§5.4 实测这
2 MiB 正好是峰值同步区间内的活跃集，一个字节都收不回来。

局限有三条：

1. liveness 是 **SSA operand 序号**，不是硬件完成时刻；它假设"用过即可覆盖"，
   与异步引擎的语义不一致，只是因为 gap barrier 恰好兜住才没出错。
2. 只能在**顺序分配时**决定，不能回头把一个已分配的 buffer 挪进后来的空洞。
3. scratch arena 与常驻区的规则是硬编码的，无法与普通 buffer 的区间统一考虑。

### 2.3 现有耦合（设计必须尊重）

- **方向**：allocate → lower → barrier。barrier 的判定完全基于**具体地址**。
- **反馈**：allocator 的 scratch 复用会让不同 async group 的区间重叠，barrier
  用 `gap-alias-sync` 兜底——即"别名"与"同步"是同一枚硬币的两面。
- **失败模式**：覆盖仍在用的 SPM 不会报错，只会错数据或挂死（K64 同类）。

## 3. 两个候选布局

### 3.1 方案 A：紧凑化放在 barrier **之前**

```text
allocate → compact → lower → barrier → llvm
```

- 优点：实现最简单（只动 `xta.alloc` 的 offset 与 scratch 属性）；barrier 看到
  新地址，会**自动**补齐任何新产生的 hazard。
- 缺点：新增的 alias 会变成新的 `gap-alias-sync`（整 worker 排空）。§5bis 已
  量化：排空次数是 30% 量级的杠杆。紧凑化可能"省了内存、赔了时间"。

### 3.2 方案 B：紧凑化放在 barrier **之后**（推荐）

```text
allocate → lower → barrier → compact → llvm
```

- 优点：不新增任何同步；紧凑化只在**已经存在全排空**的区间之间搬 buffer，
  时间中性。
- 缺点：需要在 `tx81` 层恢复"地址属于哪个 buffer"的信息，并重写地址常量。

推荐 B。它把"插入同步"与"复用内存"彻底解耦：barrier 决定顺序，compact 只
在顺序允许的地方搬家。也符合"每个 pass 功能单一"的原则。

## 4. 设计

### 4.1 共享分析：`SpmHazard`

从 `InsertBarrier.cpp` 抽出（不改变行为）：

```cpp
enum class Engine { NE, CT, DMA, Software, Scalar, Semantic, Other };
struct Access { int64_t addr, bytes; bool write; };
struct OpAccess {
  Operation *op;
  Engine engine;
  bool isData, isGap, isSemantic;
  SmallVector<Access, 6> spm;
  // ddrOrigin / ddrRead 保留，供未来 DDR 复用使用
};
struct SyncPoint { Operation *op; enum Kind { Semantic, Cpu, Ddr, GapAlias,
                                              Producer } kind; };
struct FuncModel {
  SmallVector<OpAccess> ops;          // 程序顺序
  SmallVector<SyncPoint> syncs;       // 全排空点（含插入的 barrier）
  int64_t unknownOps;                 // 地址不可解析的 op
};
FuncModel buildFuncModel(func::FuncOp, const BarrierOptions &);
bool covered(const FuncModel &, int64_t begin, int64_t end,
             ArrayRef<Access> writes, ArrayRef<Access> reads);
```

`buildFuncModel` 就是今天 `analyzeFunc` 的主体；barrier pass 继续用它插同步，
compact 用它做 `covered` 判定。两边共享同一套 `Access` 语义，不会出现"一个
pass 认为安全、另一个认为不安全"。

### 4.2 地址归属表（post-barrier 必需）

lower 会擦掉 `xta.alloc`。设计上让 allocator 输出一张 **module 属性**：

```mlir
module attributes {tx81.spm_ranges = [
  {id = 0, offset = 0,      bytes = 262144, align = 256, space = "shared"},
  {id = 1, offset = 262144, bytes = 524288, ...},
  ...]}
```

- 所有 SPM 地址都由 `kSpmBase + offset` 派生（现状确实如此），compact 用
  `[kSpmBase+offset, +bytes)` 建立 **地址 → id** 映射。
- 重写只在 `offset` 层面：所有引用该 range 的常量整体平移；`gemm_a/b/c_scratch`
  属性同样按 id 改写。
- 不选"给每个 op 打 buffer id"的方案：属性会散落在每个 op 上，且 lowering 需
  要为新 op 维护标记，维护成本更高。

### 4.3 紧凑化算法

```text
输入: FuncModel, ranges, (可选) 目标顺序
1. 计算每个 range 的 [firstAccess, lastAccess] 与冲突集合
2. 按起点排序，得到空洞 [holeStart, holeEnd)
3. 对每个 range（按 id 稳定排序）：
   a. 若原位置已是局部最优 → 跳过
   b. 在空洞里找满足对齐的候选
   c. 对每个新重叠的 range R'，检查 covered():  R 与 R' 的所有冲突访问
      之间都存在一个 SyncPoint（Semantic/Cpu/Ddr/GapAlias/Producer 任一全排空）
   d. 检查全部通过才搬；否则留在原地
4. 重写地址常量与 scratch 属性；更新 module 表
5. 断言：FuncModel.syncs 逐条不变（compact 不得增删同步）；unknownOps > 0 时
   禁止任何可能触及未知区间的搬迁
```

### 4.4 与 barrier pass 的边界（契约）

| 事项 | 归属 |
| --- | --- |
| 判断两个访问是否冲突 | `SpmHazard`（共享） |
| 决定在哪里插同步 | barrier pass（唯一） |
| 决定 buffer 放哪 | allocator（初版）+ compact（二次） |
| 能否复用某段区间 | compact，且必须调用 `covered()` |
| 依赖 NCC 窗口 | 禁止 |
| 删除/移动同步 | 禁止 |

关键不变量：**compact 之后重新跑一遍 barrier 分析，`syncPoints` 必须逐条相同。**
这条既是对 compact 的约束，也是它的调试断言（见 §5.1 I3）。

### 4.5 与 K88 的关系

K88 消除的是"同一张量存两种布局"；compact 解决的是"不同张量生命周期不重叠却
各自占位"。两者独立、可叠加。K88 之后最直接的 compact 目标是把 epilogue 的
temp/c_out 与循环中已死的 staging 完全重叠（现在 `freeAfter` 只做到一部分），
以及在 G>1 时把多个累加器的空洞互相填补。

## 5. 验收标准

### 5.1 正确性（IR 不变量，调试模式断言）

- **I1** 每个 SPM 访问的地址都落在某个已知 range 内（未知 → 报错，不静默）。
- **I2** 任意两个 buffer 的重叠区间，其冲突访问之间至少存在一个 `SyncPoint`。
- **I3** compact 前后 `FuncModel.syncs` 逐条相同（含 `gap-alias-sync` 计数）。
- **I4** `gemm_*_scratch` 与 range 表一致；不存在指向已搬走区间的属性。
- **差分测试**：同一 kernel 在 `TSM_SPM_COMPACT=0/1` 下输出逐元素一致；
  用 `testing/python/tsingmicro` 全套 + 冷缓存，并在 24/25/26 三卡并行。

### 5.2 性能门禁

- **同步数不增加**：`[tx81-barrier] ... inserted=` 与 `gap-alias-syncs=` 在
  compact 前后相同。这是硬门禁。
- **高水位**：报告 `max(offset+bytes)`，目标降低 ≥15%（K88 后仍有空位）。
- **时间**：每个 shape 变化在 ±2% 内；基准 `tsm_mlir_tx81_gemm_perf.md` §7
  不退化。
- **可行域**：至少让一个此前 SPM 超限的配置（例如 G=2 的
  `(256,512,512)`，当前差 ~64 KiB）通过编译。

### 5.3 可维护性

- 分析代码只有一份（`SpmHazard`）；barrier 与 compact 都调用它。
- 没有任何针对 GEMM 的特判；K85/K88 的特例在 P3 之后可以退化删除。
- 开关：`TSM_SPM_COMPACT=0` 回退；默认先 off，A/B 通过后再改 on。

### 5.4 P0' 实测（2026-11-14）：GEMM 形状的 slack 为 0

新增只读分析 `--tx81-spm-slack`（`tx81/Analysis/SpmSlack.cpp`，与 barrier
共享 `tx81/Analysis/SpmAccess.*`）。它按全排空同步点把函数切成区间，逐区间
统计活跃对象的并集（对象按 `(addr, bytes)` 识别），于是

```text
slack = high - max_region(union)
```

是二次紧凑化能回收的**上界**（不同区间独立看，只是上界，不是保证）。
`dev_dbg/spm/report_spm_slack.py`：

| kernel | high | peak union | holes | slack |
| --- | --- | --- | --- | --- |
| GEMM 2048³ (256,512,512) s1 | 2097152 | 2097152 | 0 | **0** |
| GEMM 2048³ (256,512,512) s2 | 2883584 | 2883584 | 0 | **0** |
| GEMM 512³ (128,128,128) s1 | 196608 | 196608 | 0 | **0** |
| GEMM 2048³ (256,512,512) G=2 | 2883584 | 2883584 | 0 | **0** |

原因就是 §3 的屏障结构：每个 K 步只有一条同步点（norm→gemm 之前），因此
区间 `[barrier_i, barrier_{i+1})` 同时包含 `gemm i` 和 `step i+1` 的两次
staging、两次 norm，`{A, B, a_scratch, b_scratch, C}` 全部活跃且两两不能
重叠，peak 区间正好铺满高水位。唯一可能的洞是 A staging 死后的 256 KiB，
而唯一候选 `a_scratch` 由读 A 的那条 `channel_norm` 命令写出，属于 op 内
读写重叠，不能复用。**§5.2 的 ≥15% 目标在目标形状上不可达（上界 0），
P1–P3 暂停。**

两个附带结论：

- **分析此前看不见 DMA 写 staging**：`constInt` 只折叠 `addi`，而 lowering
  生成 `addi(base, muli(idx, bytes))`，所以参考 kernel 的 9 条 `rdma4d`/
  `wdma4d` 目标全部计入 `unknown`。现在补上 `muli`/`subi`/整型 cast 折叠，
  `unknown=0`，且 barrier 的插入结果逐条不变（`inserted=5`）。这是
  `covered()`/I1 能成立的前提。
- **唯一报出 slack 的 reduce kernel 是死分配**：`(32,256)` f32 的 reduce
  在 `xta` 层有 4 个 shared alloc，其中两个从未被引用，白占 32896 B
  （slack 的上界就是这个数）。已由 `--xta-spm-allocate` 在分配前擦除，
  高水位降到 34544；与生命周期无关。

**P2 探针（同日，结论：关闭该方向）**：`TSM_BLOCKED_STAGING=1` 让 A staging
直接落在 engine 需要的 blocked 布局，参考形状高水位从 2097152 降到
1835008（−256 KiB），slack 仍为 0。只省一半的原因是 K84 只覆盖 A（B 仍要
norm scratch）。该路径默认关闭，追加实验确认它不能靠描述符优化救回来：

- 把"每个 64 元素 block 一条 descriptor"改成**单条** descriptor（多一个
  block 迭代轴，`iterations = [rows, blocks, 1]`）后，2048³ 仍是
  **1.8972 ms**（基线 1.0069 ms），与 8 条 descriptor 的 1.93 ms 无差别。
- 根因：DMA 描述符的 stride 集只作用于**源侧**，目的端必须按迭代顺序紧凑
  排布（`tsm_mlir_tx81_dma.md` §7）；blocked 布局的最内层 run 恒为 64 个
  f16（128 B），远低于 1 KB 的带宽拐点。
- 结论：从行主序 DDR 源做 blocked staging 不可行。要吃这 256–768 KiB，只能
  在 DDR 侧预打包成 blocked 布局后用大段连续 run 搬运（需要执行层/接口支持，设计见 `tsm_mlir_tx81_blocked_prepack.md`）。

**P2b 探针（同日，结论：同样关闭）**：改用 `tx81.gatherscatter` 直写 blocked
staging——它同时带源/目的 stride，理论上一条命令就能完成变换。A、B 都标记
blocked 后 IR 正确（8 条 gatherscatter、`channel_norm=0`、`rdma4d=0`，高水位
1835008、slack=0），但设备结果**不正确且慢 7.3 倍**：

```text
baseline:              0.9964 ms   max_err 0        PASS
gather blocked:        7.2882 ms   max_err nan      FAIL
```

- 性能原因与 P2 相同：源侧仍是 64 个 f16（128 B）的行 run，TDMA 也无法把
  row-major 源拼成大块读。
- 正确性原因未定论，最可能的是 `iter_h = 256/512` 超过硬件迭代计数字段宽度
  （int8 的现有用法都 ≤ 32），可留待需要时验证，但性能已经否决该路径。
- 顺带测到的一个结构性事实：**A、B 都去掉 norm scratch 后，峰值不再是 GEMM
  区间（1280 KiB），而是 epilogue 的 f32 shadow（512 KiB，总 1792 KiB）**。
  已单独修掉：`cast(x)` 不再经过 f32 shadow（`isPureNarrowCast`，
  `tsm_mlir_tx81_spm_allocator.md` §5.4）。默认路径的高水位仍是 GEMM 区间的
  2 MiB，这次修改是为将来的 blocked staging / DDR 预打包铺路。预打包的设计见
  [`tsm_mlir_tx81_blocked_prepack.md`](tsm_mlir_tx81_blocked_prepack.md)。

分配器侧的无同步风险改进（最佳适配 + 切块）已在同一次改动落地：参考 GEMM
的布局与 barrier 计数逐字不变；`gemm_scratch_overflow_kernel` 原先超限的
形状现在因为复用释放块的残余而恰好放下（测试已改为更大的形状继续守住
容量报错路径）。改动细节见
[`tsm_mlir_tx81_spm_allocator.md`](tsm_mlir_tx81_spm_allocator.md)。

## 6. 风险与缓解

| 风险 | 后果 | 缓解 |
| --- | --- | --- |
| 地址归属错误 | 静默覆盖 | range 表 + I1 断言 + `TSM_SPM_COMPACT=0/1` 差分 |
| 引入了未被同步覆盖的 alias | 错数据/挂死 | `covered()` 检查，失败即不搬；I2 断言 |
| barrier pass 未来演进 | compact 的假设失效 | 共享 `FuncModel`；I3 检查 sync 点不变 |
| 无法解析地址的 op | 误判为"无访问" | `unknownOps > 0` 时禁止相关搬迁（保守） |
| 性能回退 | 时间变慢 | 同步数硬门禁 + ±2% 时间门禁 |

## 7. 分阶段落地

| 阶段 | 内容 | 验收 |
| --- | --- | --- |
| **P0** | 抽出 `SpmHazard`，barrier pass 行为不变 | 全套件 214 passed + IR 文本完全一致 |
| **P1** | 新增 `--tx81-spm-compact`，只处理共享 buffer（不含 scratch），默认 off | I1–I4；高水位下降；时间 ±2% |
| **P2** | 纳入 per-op scratch arena 与常驻区 | 同上 + G=2 可行 |
| **P3** | 默认开启；删除 `persistentC` 等特例 | 基准更新；完整回归 |

**P0'（2026-11-14）之后暂停 P1–P3**：只读 slack 分析在所有 GEMM 形状上给出
上界 0（§5.4），即目标场景没有可回收的放置空位。在出现真正报出非零 slack
的形状之前，继续投入 compact 只会增加风险而不降高水位。若要继续降 SPM，
杠杆是"消除重复表示"（让 staging 直接落在 engine 需要的 blocked 布局，
从而去掉 norm scratch），不是放置。

## 8. 待确认的开放问题

1. **`kSpmBase` 的语义**：已确认 `XtaToTx81.cpp:39` 定义 `kSpmBase = 0x10000`，
   所有 shared 地址都是 `kSpmBase + offset`，因此地址归属表可以按 offset 建立。
   仍待确认的是 `kFillScratchAddress = kSpmBase + kSpmAllocatableBytes` 这块
   fill staging 是否也参与复用（预期不参与）。
2. **range 表的可见性**：module 属性在 `--tx81-to-llvm` 之后还会保留吗？若会，
   需要在生成 CRT 调用时忽略它（预期无副作用，但要验证）。
3. **scratch 的区间归属**：per-op scratch 今天不是 `xta.alloc`，而是 allocator
   直接写进 `gemm_*_scratch` 属性。P2 需要把它们也登记成 range，才能参与复用。
4. **与 DDR 的复用**：本设计只覆盖 SPM；DDR workspace 目前还是参数指针，不在
   范围内（但 `Access` 已保留 ddrOrigin，未来可扩展）。
5. ~~**死分配**~~：`(32,256)` f32 的 reduce 在 `xta` 层有 4 个 shared
   alloc，其中两个没有被任何 op 引用，白占 32896 B。现在由
   `--xta-spm-allocate` 在分配前擦除，参考 kernel 的高水位从 67312 降到
   34544（`tsm_mlir_tx81_spm_allocator.md` §5.4）。
