# TX81 SPM 分配器（`--xta-spm-allocate`）

说明 `xta` 层 SPM 分配器的模型与 2026-11-14 的改动（首适配 + 复用不切块 →
最佳适配 + 切块）。生命周期/二次紧凑化的设计背景见
[`tsm_mlir_tx81_spm_lifetime.md`](tsm_mlir_tx81_spm_lifetime.md)。

Last updated: 2026-11-14.

## 1. 位置与职责

- 代码：`tilelang/tsingmicro/lib/Conversion/XtaToTx81/XtaSpmAllocate.cpp`
- pass：`--xta-spm-allocate`，`OperationPass<ModuleOp>`，在 `--xta-to-tx81`
  之前运行（`tilelang/tsingmicro/codegen.py`）。
- 输入是带 `xta.alloc` 的 `xta` IR；输出只多一条
  `allocation.offset` 属性（DDR 分配也写同一属性）。
- 它**只决定地址**：不做语义变换，不插入/删除 op，不碰同步。所有 SPM 地址
  最终由 `--xta-to-tx81` 写成 `arith.constant(kSpmBase + offset)`。

SPM 几何常量与访问模型一起放在
`tilelang/tsingmicro/include/tx81/Analysis/SpmAccess.h`，分配器、lowering 和
只读分析共用一份，避免三处各写一套数字。

| 常量 | 值 | 含义 |
| --- | --- | --- |
| `kSpmBase` | `0x10000` | SPM 地址空间起点 |
| `kSpmTotalBytes` | 3 MiB | 每 tile SPM 总量 |
| `kSpmWindowBytes` | 64 KiB | 两端保留窗口的粒度 |
| `kFillScratchBytes` | 64 KiB | global-fill staging 固定窗口 |
| `kSpmAllocatableBytes` | 2949120 | 分配器可用容量（offset 0 起） |
| `kFillScratchAddress` | `kSpmBase + 2949120` | fill staging 的固定地址 |

## 2. liveness 模型

分配器不建 CFG，按一条直线看程序：

1. `func.walk` 给每个 op 一个递增序号；
2. 每个 `xta.alloc` 的结果值记录 `firstUse` / `lastUse`（其作为 operand 的
   首次/末次出现序号）；
3. 从未被使用的 buffer 用 `allocPos`（alloc 自身的位置）兜底；
4. 一个 buffer 在 `firstUse` 开始占用、在 `lastUse` 之后可被复用。

这是**粗粒度、按 SSA 序号的 liveness**，不是异步引擎的真实完成时刻。它成立
的前提是 barrier pass 在 lowering 之后按具体地址兜住 gap 类 hazard（见 §6）。
把 liveness 换成"完成时刻"是生命周期设计要解决的问题，本次没有改。

DDR（`memory_space != Shared`）走独立的 bump 指针 `ddrOffset`，不参与 SPM
块表复用。

## 3. 块表与 `freeAfter` 语义

```cpp
struct SharedBlock {
  int64_t offset;
  int64_t capacity;
  int64_t freeAfter;   // 该区间从这个 op 序号之后可以再分配
};
```

- 表里既有"当前被占用、将来会空出来"的区间，也有真正的空闲残余；
- 复用条件是 **`block.freeAfter < start`（严格小于）**，即旧使用者最后一次
  访问必须严格早于新 buffer 的第一次访问；
- 新分配的 buffer 以 `lastUse` 作为自己那条记录的 `freeAfter`；
- 表不做合并（见 §8）。

## 4. 改动前的两个浪费点

旧实现：

```cpp
for (SharedBlock &block : sharedBlocks) {
  if (block.freeAfter < start && block.capacity >= bytes &&
      block.offset % alignment == 0) {
    offset = block.offset;
    block.freeAfter = freeAfter;   // 整块按新 buffer 的死亡时刻重记
    break;
  }
}
```

1. **首适配**：第一条能放下的块就用，不与更紧的块比较，容易先啃掉大洞。
2. **复用不切块**：`capacity` 不变、`freeAfter` 被覆盖成新 buffer 的死亡
   时刻，于是"512 KiB 洞放进 256 KiB buffer"后，剩下 256 KiB 在新区块死亡
   前不可用，等价于泄漏一半。
3. **只认块首对齐**：`block.offset % alignment == 0`，块内部本来可用的对齐
   位置被浪费。

## 5. 改动后的算法

### 5.1 选择：best-fit，按对齐后的可用字节

```cpp
for (int64_t index = 0; index < sharedBlocks.size(); ++index) {
  const SharedBlock &block = sharedBlocks[index];
  if (block.freeAfter >= start) continue;
  int64_t base = alignTo(block.offset, alignment);
  int64_t room = block.offset + block.capacity - base;
  if (room < bytes) continue;
  if (best >= 0 && room >= bestRoom) continue;  // 取最紧；平局保留先出现的
  best = index; bestRoom = room; offset = base;
}
```

- 比较 `room`（扣掉对齐浪费后的可用空间）而不是 `capacity`；
- 允许在块内部对齐后放置；
- 平局取先插入的记录，保证同一份 IR 的布局稳定可复现。

### 5.2 切分：一次复用最多留下三条记录

```cpp
SharedBlock block = sharedBlocks[best];
sharedBlocks.erase(sharedBlocks.begin() + best);
if (offset > block.offset)                       // 前缀（对齐丢掉的头部）
  sharedBlocks.push_back({block.offset, offset - block.offset, block.freeAfter});
sharedBlocks.push_back({offset, bytes, freeAfter}); // 本次占用
int64_t blockEnd = block.offset + block.capacity;
if (offset + bytes < blockEnd)                   // 后缀
  sharedBlocks.push_back({offset + bytes, blockEnd - offset - bytes, block.freeAfter});
```

| 区间 | `freeAfter` | 含义 |
| --- | --- | --- |
| 前缀 `[block.offset, base)` | 旧值 | 旧使用者死亡时已空闲，无需等新 buffer |
| 占用 `[base, base+bytes)` | 新 buffer 的 `lastUse` | 与旧实现一致：死亡后可再复用 |
| 后缀 `[base+bytes, blockEnd)` | 旧值 | 同上，立即可供后续更小的 buffer |

零长度前缀/后缀不写入表。

### 5.3 bump 路径与容量门禁（未变）

找不到可用块时仍在顶部 `alignTo(spmOffset, alignment)` 分配，容量检查仍是
`offset + bytes > kSpmAllocatableBytes`，报错文案与 `spmOffset` 推进方式不变。

### 5.4 死分配与 blocked staging

两条与"预留了却没人访问"有关的规则，都在分配前处理：

- **删除死分配**：TIRX 会为 tile op 保留 fragment 影子 buffer（例如一个
  `xta.reduce` 背后的 `a_frag`/`r_frag`），而 TX81 emitter 直接降级 tile op、
  从不引用它们。两道防线：emitter 的 `_is_unused_shadow` 直接不为这类影子发
  `xta.alloc`（源头），分配器仍保留一次 `use_empty()` 擦除（兜底，覆盖非
  emitter 生成的 IR）。否则它们会占住 SPM 并出现在 slack 报告里当"空洞"。
  参考 reduce kernel 的 `xta.alloc` 从 4 个降到 2 个。
- **blocked A 不预留 scratch**：A staging 若已经是 engine 的 blocked 布局
  （K84），`xta-to-tx81` 会跳过 channel norm，分配器必须用同一个谓词
  （`isBlockedBuffer`）跳过 `gemm_a_scratch` 的预留。此前两边不一致，分配器
  白留 256 KiB，正好是参考形状 slack 报告里那个洞。
- **纯窄化 cast 不预留 f32 shadow**：emitter 把 `cast(x)` 写成
  `xta.elementwise add 0`；当唯一输入已是 f32、输出是 f16/bf16 时，
  `xta-to-tx81` 直接把输入转成输出，不再经过 f32 shadow。谓词
  `tx81::isPureNarrowCast` 放在
  `include/tx81/Conversion/XtaToTx81/ElementwiseCast.h`，分配器与 lowering
  共用同一份。K88 的 GEMM epilogue 因此少预留 512 KiB。

### 5.5 scratch arena 与累加器（未变）

普通 buffer 分配完后：

- `scratchBase = alignTo(spmOffset, kGemmAlignmentBytes=256)`；
- 每个 op 把自己的 scratch 游标重置到 `scratchBase`，所以连续 op 复用同一
  片 arena，峰值是单个 op 的 scratch 组；
- 链式累加器（`c_prime`/`c_drain` 关闭）从 SPM 顶部预留，`arenaLimit` 把
  普通 arena 压在其下（K85/K87）；
- K88 的 blocked 累加器直接住在 kernel 自己的 C buffer 里，取该 buffer 的
  `allocation.offset`，不额外预留。

这些路径不参与块表，因此本次切块改动不会改变它们；但它们按 `spmOffset`
起算，会间接享受更紧凑的普通 buffer 布局。

## 6. 为什么没有新增同步风险

- 分配器只写 `allocation.offset`；barrier pass 在 `--xta-to-tx81` 之后按
  **具体地址**重新判定，任何新的别名都会走现有规则（R1 硬件保序、
  R2/R2b/R2c、R4 CPU）。
- 复用门槛 `freeAfter < start` 对每个子区间继续成立：残余能提前使用，是
  因为它的旧使用者确实更早死亡，而不是放宽了条件。
- 实测参考形状（2048³、tile 256x512x512、f16、`num_stages=1`）的 `tx81`
  IR 与改动前逐字节相同，`[tx81-barrier]` 的
  `gap=5 gap-syncs=5 … inserted=5` 也相同。

## 7. 实测效果

- **参考 GEMM 布局不变**：高水位仍由 scratch arena 决定（2 MiB），普通
  buffer 的复用顺序没有变化。
- **释放块的残余可用**：`gemm_scratch_overflow_kernel`（`F` = 1200000 个
  f16）原先 `b` 只能 bump 到 2400000，现在复用 `f` 释放块的残余落在
  131072，省 131072 B，该形状从"超限"变为可编译。
- **回归**：该测试改用 `F` = 1300000 继续守住容量报错路径；新增
  `test_spm_allocator_reuses_split_remainder` 断言三个 alloc 的偏移为
  `[0, 0, 262144]`（后者正是 512 KiB 洞被 256 KiB buffer 占用后的残余）。

## 8. 已知局限与后续

- **不合并相邻空闲块**：前缀/后缀会长期留在表里，条目上界是 alloc 数量的
  常数倍；规模很小。若将来出现碎片问题，可在每轮分配后按 offset 排序合并。
- **未对齐的前缀残余**：以原 offset 留在表里，放置时再 `alignTo`，极端情况下
  退化成不可用碎片（不会出错，只是浪费）。
- **liveness 仍是 SSA 序号**：不建模异步引擎的完成时刻；真正的"完成感知"
  放置需要已暂停的 compact 设计（见生命周期文档 §5.4）。
- **scratch arena 不会回填早期空洞**：它仍从 `spmOffset` 起，只做 per-op
  复用。这是 compact 的职责，当前没有收益（同文档实测 slack=0）。
- **DDR 不复用**：DDR 分配仍是单调 bump。

## 9. 测试

- `testing/python/tsingmicro/test_tsingmicro_opt.py::test_spm_allocator_reuses_split_remainder`
  —— 切块后的偏移断言。
- `testing/python/tsingmicro/test_tsingmicro_gemm.py::test_gemm_rejects_scratch_overflow`
  —— 容量门禁仍生效。
- `testing/python/tsingmicro/test_tsingmicro_barrier.py` 里的报告断言
  —— reference kernel 的同步计数未变。

## 10. 参考

- `tilelang/tsingmicro/lib/Conversion/XtaToTx81/XtaSpmAllocate.cpp`
- `tilelang/tsingmicro/include/tx81/Analysis/SpmAccess.h`
- [`tsm_mlir_tx81_spm_lifetime.md`](tsm_mlir_tx81_spm_lifetime.md)（生命周期
  模型、slack 实测、compact 设计）
- [`tsm_mlir_tx81_gemm_constraints.md`](tsm_mlir_tx81_gemm_constraints.md)
  §3.1（256 B bank-word 对齐来源）
