# tx81 的 if / select 能力缺口

状态：分析完成（2026-11-23）；同日实现并设备验证了 Phase 1（比较 + 算术 select）；
2026-11-26 实现并设备验证了 Phase 2（语句级 `if`：常量折叠 + 动态 `scf.if`，以及
`T.Parallel` 内的元素级条件：select 化的 store + 索引 ramp）。同日还支持了同一
`T.Parallel` 内的多 store 与元素级 `T.atomic_add/max/min`（K22）。2026-11-30 补上
了一个相关缺口：谓词里的 per-row 标量若直接来自**内核参数（DDR）**，发射器现在先把
它搬进 SPM 再交给向量指令（此前报 `elementwise inputs must be SPM buffers`，即
top-k "掩掉已选专家" 的阻塞）。剩余：两个不同目标 buffer 的元素级 if/else、有条件
的元素级 atomic，以及运行期 **SSA 标量**（非 buffer，如 `load_scalar` 结果）作为
元素级操作数（0-dim 标量，§5）。

用途：回答"发射器 if/select 解锁"要做什么、为什么值得做、现在能做什么。文中所有
"当前不支持"的结论都由最小 kernel 实测得到（复现见 §7），不是从文档转抄。

## 1. 任务含义：两个不同的层次

TileLang 前端里的"条件"有两种形态，对应编译器里两个不同的位置：

| 层次 | 前端写法 | TIRX 节点 | 语义 | 当前状态 |
| --- | --- | --- | --- | --- |
| 表达式级 select / compare | `T.if_then_else(a[i] > b[i], a[i], 0.0)`、Python 三元式、`where`、`masked_fill` | `tir.Call("tir.if_then_else")`、`tir.Select`；比较是 `tir.LT/LE/GT/GE/EQ/NE` | 逐 lane 的谓词，产物是 mask 或 0/1 值 | 已支持（Phase 1） |
| 语句级 if | `if cond: T.copy(...)`、causal/边界循环 | `tir.IfThenElse` | 一段 tile op（DMA/GEMM/reduce）是否执行 | 已支持（Phase 2） |
| 元素级 if（`T.Parallel` 内） | `if j < 32: c[j] = a[j]` | `tir.IfThenElse` 包住一个 `BufferStore` | 逐 lane 选择是否写入；false lane 保留旧值 | 已支持（Phase 2，select 化） |

两者不能混谈：

- **select/compare** 是向量谓词，本质是一条向量比较加一次按位/算术选择，不改变
  程序的 op 序列；
- **if** 是控制流，决定 op 是否发射，牵涉分支、异步引擎和 barrier 的交互。

真正解锁算子覆盖的是前者；真正解锁 varlen、条件搬运和持久化 kernel 的是后者。
本任务两者都覆盖，但优先级和风险差别很大（§5）。

## 2. 当前现状

### 2.1 编译链路

```text
TIRX
  -> tilelang/tsingmicro/emit/emitter.py    Python 发射器，规划 T1..T4
  -> Xta dialect (MLIR)
  -> tsm-opt: --xta-spm-allocate
              --xta-to-tx81
              --tx81-insert-barrier
              --tx81-to-llvm
  -> mlir-opt --convert-func-to-llvm --convert-arith-to-llvm
  -> clang (riscv64) + libvr.a (CRT)
```

`tsm-opt` 的 pass 列表在 `tilelang/tsingmicro/codegen.py` 的 `device_passes()`
中拼装；`mlir-opt` 的收尾转换在 `tilelang/tsingmicro/compile.py`。

### 2.2 发射器已支持的能力

发射器把 TIRX 映射成四类计划：

| 计划 | 负责 | 已支持 |
| --- | --- | --- |
| T1 | 语句与搬运 | `copy`（含 4-D strided 描述符）、`fill`、`copy_region`、gather-scatter |
| T2 | 逐元素 | 二元 `add/sub/mul/div/max/min`；广播 full/inner/outer/general + scalar；一元 `abs/sqrt/rsqrt/exp/exp2/log2/ln/tanh/sigmoid/neg/recip`；`Cast`；affine 索引 gather |
| T3 | 归约/扫描 | `sum/avg/max/min/mul`（仅 clear 形式）、`cumsum`、`pad` |
| T4 | GEMM | f16/bf16/int8、四种转置、f32 累加、`accumulate`/`c_prime`/`c_drain` |

语句分派只接受 `SeqStmt`、`SBlockRealize`、`SBlock`、`For`、`Bind`、`Evaluate`
（`emit/emitter.py` 的 `_emit_stmt`）；`For` 的 serial 形态被完全展开，parallel
形态要求循环体（剥掉单元素 `SeqStmt` 后）**恰好是一个 `BufferStore`**
（`_emit_parallel`）。

逐元素表达式的识别表只有六个算术节点（`_ELEMENTWISE_OPS`）和一组一元调用
（`_UNARY_CALLS`）。比较、逻辑、select 都不在表内。

### 2.3 实测边界

四个最小 kernel 的当前报错：

| 写法 | 报错 |
| --- | --- |
| `c[i] = T.if_then_else(a[i] > b[i], a[i], b[i])` | `T2 emitter does not support elementwise expression Call` |
| `c[i] = T.cast(a[i] > b[i], "float32")` | `T2 emitter does not support elementwise expression LT` |
| `if a[i] > b[i]: c[i] = a[i]`（`T.Parallel` 内） | `T2 emitter supports one BufferStore per T.Parallel loop` |
| `if k == 2: ...`（serial 循环内，条件为常量） | `T1 emitter does not support TIRX node IfThenElse` |

注意第 3、4 条的顺序：`T.Parallel` 内的 `if` 先被"单 store"规则拦住；serial
循环里的 `if` 即使条件在展开后是常量，也仍落到 `IfThenElse` 的默认分支。

### 2.4 前端归一化

Python 三元式和 `T.if_then_else` 在 TIRX 中都归一化成 `T.if_then_else(...)`
这个 `Call`（§7 的 TIR 打印可验证）。因此发射器侧至少要认识两类节点：

- `tir.Call`，名字为 `tir.if_then_else`；
- `tir.Select`（其他前端或后续 surface 可能直接产生）。

两者语义不同：`Select` 两边都会求值，`if_then_else` 可以短路。向量引擎通常两边
都会算，所以向量化 lowering 应采用 `Select` 语义；只有当未选中分支包含可能越界或
有副作用的操作时，短路语义才成为正确性要求。

目前 `tilelang.language` 没有 `T.Select` 或 `T.where` 的公开 surface。

### 2.5 现有绕过方式

| 场景 | 当前绕法 | 代价 |
| --- | --- | --- |
| MaxPool indices | `abs(a - max)` 恰好为 0 作相等标志，`min(abs(d) * BIG, 1)` 生成 0/1 | 依赖有限值假设与常数选择 |
| All/Any on bool | 精确 0/1 算术：`any = min(sum, 1)`，`all = 1 - min(n - sum, 1)` | numeric 输入无法表达真值比较 |
| RoPE 成对旋转 | affine 索引 + SPM gather-scatter | 多一次 SPM 往返 |
| pooling padding / ceil tail | host 侧预处理 | 额外 DDR 读写与主机同步 |
| GEMM / pooling 非整除边界 | host padding，kernel 不做谓词 | 不支持任意 shape |
| 超宽 softmax 行 | streaming 分块 | 多次遍历 |
| `pow` | `exp2(y * log2(x))` | f16 相对误差约 1.5e-3，已登记为 fidelity 例外 |

这些绕法都消除了"条件"这个原语，但每一处都对应额外流量、额外表、精度折衷或
特殊路径。

## 3. 硬件与 CRT 已具备的原语

这是本任务最重要的现状发现：**硬件/运行时的能力远大于当前编译器表面**。

仓库自带的 `tilelang/tsingmicro/crt/lib/Tx81/` 已经实现，vendor 的
`instr_adapter_plat.h` 也已声明：

| 能力 | 入口 | 说明 |
| --- | --- | --- |
| 向量比较 | `relation.c`：`__{Bool}EqualVV`、`UnEqualVV`、`GreaterVV`、`GreaterEqualVV`、`LessThenVV`、`LessEqualVV` | 六种谓词；每类还有 `VS`（对标量）、`VuV`（unit 广播）、`Loop` 变体；`Bool` 与值两种输出 |
| 逻辑/位运算 | `logic.c`：`__AndVV`、`__OrVV`、`__XorVV`、`__BoolNotV`、`__BoolAndV`、`__BoolOrV`、`__BoolXorV` | |
| argmax / argmin / count | `argmax.c`、`argmin.c`、`count.c` | 直接对应 reduction family 的缺口 |
| 逐元素 select | `mask_move.c`：`__MaskMove` | 见下方警告 |
| 一元数学 | `sin.c`、`cos.c`、`pow.c`、`softplus.c`、`gelu_none.c`、`op_gelu.c` 的 `get_erf_value`、`lut16.c`、`lut32.c` | sin/cos 有独立入口；erf 由表/多项式提供，可包成一元 op |
| 卷积/几何 | `img2col.c`、`conv.c`、`bilinear.c`、`pad.c`、`transpose.c`、`rotate*.c`、`mirror.c` | 卷积族的现成原语 |
| 随机源 | `randgen.c` | dropout 的另一条线 |

**警告（select 语义待确认）**：vendor 的 `RcsMaskDataMove::MaskMove` 签名是
`(instr, src0_addr, uint32_t mask, dst_addr, elem_count, fmt)`，mask 是标量而不是
向量。它更像 worker/unit 掩码，而不是逐 lane 的谓词。逐 lane select 很可能要用
"比较得 0/1 + `f + m * (t - f)`"的算术组合实现，或者先确认是否有未暴露的谓词
指令。

2026-11-24 更新：`__MaskMove` 的语义已确认（对照 triton_tx81 的 MK 实现与 `tx.mask_move`
lowering）：它是**逐 lane 谓词拷贝**——mask 元素非零的 lane 从 src 拷到 target，其余 lane
保持 target 原值；mask 是与数据同 fmt 的逐 lane 0/1 缓冲。据此新增了 `xta.select`
（先 `memcpy(false)` 再 `mask_move(true, mask)`），`Where`/`MaskedFillScalar`/`NanToNum`
已切换到该原语，NaN/inf 语义精确。注意：allocator 会在 select 之后复用 mask scratch，
所以 lowering 在每个 select 末尾显式插入 barrier，否则后续 DMA fill 会与 CGRA 读竞争。

2026-11-23 实现记录：按算术组合实现，未使用 `__MaskMove`。关系指令采用**值形式**
（`__EqualVV` 等，写 1.0/0.0），Bool 形式不参与 lower；设备探针
（`dev_dbg/tileops_tsm/probe_compare_semantics.py`）在 f16/bf16/f32 上覆盖
±inf、NaN、±0.0 的 81 组组合，int8 掩码字节只有 {0, 1}，与 torch 逐元素一致
（0/81 不一致）。select 的两种精确形式：

- `where(m, a, b) = a*m + (b - b*m)`；
- `masked_fill(x, m, v) = x - x*m + v*m`。

m 精确为 0/1 时，被屏蔽项是精确的 0，减法和加法只加精确零，因此未选中分支保持
逐位不变。`a*m + (b - b*m)` 比 `b + m*(a-b)` 更稳：后者在 `a-b` 溢出为 inf 时
会产生 `0*inf = NaN`。

比对照射到仓库：

- `include/tx81/Dialect/IR/Tx81Ops.td` 只包装了 arith/convert/reduce、
  GEMM、DMA、barrier、cumsum、channel norm、gather-scatter 等，没有 compare /
  logic / select / argmax；
- `src/tsingmicro/dialect/XtaAttrs.td` 的 `ElementwiseKind` 只有 6 个算术 kind，
  `UnaryKind` 只有 11 个；
- `lib/Conversion/XtaToTx81/XtaToTx81.cpp` 的 `formatCode()` 已支持
  INT8/INT16/FP16/BF16/INT32/FP32，说明数据格式不是障碍；
- `lib/Conversion/Tx81ToLLVM/Tx81ToLLVM.cpp` 只映射已经存在的 Tx81 op。

因此 `support.py` 与 backlog 中"没有比较/选择指令"的表述，准确的含义是
**当前编译器表面没有**，而不是芯片没有。

## 4. 意义

### 4.1 直接解锁的算子

以下统计基于 2026-11-23 的 `../TileOPs` manifest（`tileops_tsm.support.matrix()`
可复现），只计 `status == implemented` 且当前被拒绝的算子。

| 组 | 算子数 | workloads | dtype cases | 依赖 |
| --- | --- | --- | --- | --- |
| 比较 Eq/Ne/Gt/Ge/Lt/Le | 6 | 31 | 79 | relation |
| where / masked_fill（scalar、tensor） | 3 | 9 | 24 | relation + select |
| sign / nan_to_num / isnan / isinf / isfinite | 5 | 10 | 25 | relation / select |
| all / any / count_nonzero / argmax / argmin | 5 | 20 | 45 | 比较 + reduce/argmax |
| bitwise and/or/xor/not | 4 | 18 | 43 | logic + 整数 staging |
| floor/ceil/round/trunc/remainder/floor_divide | 6 | 16 | 39 | 比较/选择或新一元 op |
| sin / cos / erf | 3 | 10 | 24 | sin/cos 有 CRT 入口；erf 由 `get_erf_value` 提供 |
| dropout | 1 | 2 | 3 | randgen（相邻任务） |

仅"比较 + select + 谓词一元"就是 **14 个算子、50 个 workload、128 个 case**，
全部是 elementwise，改动集中、设备验证成本低。另有 4 个逻辑算子和 5 个
argmax/count 类算子可以复用同一条链路。

当前总盘：manifest 的 206 个 implemented 算子中，86 个已服务、120 个被拒绝，
共 1163 个 workload / 1616 个 dtype case 未验证。2026-11-23 落地比较与 select 后为
94 个已服务、112 个被拒绝。

### 4.2 对后续波次的作用

| family | 未服务算子 | workloads | if/select 的作用 |
| --- | --- | --- | --- |
| attention | 22 | 234 | causal/window/softcap mask、decode 的 KV 边界 |
| linear_attention | 10 | 265 | chunk 内掩码、状态递推的条件更新 |
| moe | 12 | 123 | routing/top-k mask、expert 选择 |
| mamba | 10 | 47 | chunk 边界与状态条件 |
| convolution | 3 | 43 | padding 边界（另有 im2col/conv 原语路线） |

需要明确：这些大族**不是只靠 if/select 就能全部解锁**。varlen / paged / MoE
还需要动态 shape 与运行期索引（backlog "符号/动态 shape" 项），`T.Persistent`
还需要保留循环结构。if/select 是必要但不充分条件。

### 4.3 工程收益

- 去掉 host padding、host gather 表、`abs(a - max)`、`min(sum, 1)` 这类特例，
  减少 DDR 流量和主机同步；
- 用硬件谓词替代算术近似，收敛 `pow` 一类的 fidelity 例外；
- 一次设计同时收敛同源缺口：K22（一个 `T.Parallel` 只能一个 `BufferStore`）、
  K44（select/cast 被拒）、B1（`if` 分支）、B2（多 store 与元素级 atomic）。

## 5. 实现方案

### 5.1 Phase 1：表达式级 compare / select

目标：打通"比较 -> mask/0-1 -> select -> 存储"的最小闭环，先服务 elementwise
family，并为 attention 的 mask 提供原语。

1. **语义决策（先于编码）**
   - mask 表示：逐 lane i8 0/1，还是位打包（bit mask）。这决定 `Count`、
     reduce、以及后续 `BoolAnd/Or` 的接法；
   - NaN/inf 语义：比较指令是否遵循 IEEE（NaN 与任何值比较为假、`x != x` 为真）；
     `isnan` 可用 `x != x` 还是需要专用原语；
   - `Select` 与 `if_then_else` 的短路差异在向量化后如何处理。
2. **Xta dialect**
   - `src/tsingmicro/dialect/XtaAttrs.td`：`ElementwiseKind` 增加
     `Lt/Le/Gt/Ge/Eq/Ne`，或新增独立的 `CompareKind`；
   - `src/tsingmicro/dialect/XtaOps.td`：选择"扩展 `elementwise`"还是新增
     `xta.compare` / `xta.select`。扩展已有 op 的改动面更小，但谓词与 dtype
     规则会变复杂；
   - `XtaDialect.cpp`：补 verifier（bool/i8 输出、两侧广播、mask 操作数类型）。
3. **tx81 dialect 与 lowering**
   - `include/tx81/Dialect/IR/Tx81Ops.td`：新增 relation op（谓词属性、
     VV/VS 形式、Bool 或值输出）与 logic op；
   - `lib/Conversion/XtaToTx81/XtaToTx81.cpp`：compare kind 映射到 relation；
     select 若无逐 lane 原语，用"比较得 0/1 + `f + m * (t - f)`"算术组合；
   - `lib/Conversion/Tx81ToLLVM/Tx81ToLLVM.cpp`：映射到 `__Bool*VV`、`__*VS`、
     `__AndVV` 等 CRT 符号。
4. **Emitter**（`tilelang/tsingmicro/emit/emitter.py`）
   - `_ELEMENTWISE_OPS` 与 `_expr_children` 增加比较节点；
   - `_emit_store_value` / `_eval_operand` 识别 `tir.if_then_else` Call 与
     `tir.Select`，递归物化 cond/true/false 临时 buffer；
   - 比较与 select 的广播分类沿用现有的 full/inner/outer/scalar 机制；
   - 允许 bool/i8 作为输出与中间 dtype；
   - `_collect_reads`、`_reusable_temps` 等辅助逻辑同步。
5. **验证**
   - 先在 `dev_dbg/tileops_tsm/` 做设备 probe，确认 Bool 输出编码、NaN、
     整数 format 与精度；
   - `src/tsingmicro/test/XtaDialectTest.cpp` 增加 dialect/verify 用例；
   - `testing/tileops_tsm/` 增加最小回归，再跑
     `./run_tsm_mlir_tests.sh --timeout 2400`。

**首个垂直切片建议**：`GtFwdOp` 或 `WhereFwdOp`。它同时覆盖比较、广播、
mask/select 与存储，跑通一个就验证了整条链路。

### 5.2 Phase 2：语句级 if —— **已实施（2026-11-26）**

两步都已落地，风险按原计划分开处理：

1. **静态条件折叠（低风险）**
   - `_emit_stmt` 遇到 `tirx.IfThenElse` 先调 `_const_condition`，它用 `_const_int`
     折叠展开后的循环常量（`IntImm`、`_loop_consts` 中的变量、加减乘、整除/取模、
     比较、and/or/not）；
   - 能判定则只发射被选中的分支，另一支完全不出现（测试用
     `test_static_if_folds_at_emit_time` 断言 MLIR 里没有 `scf.if`）。
2. **动态分支**
   - builder 增加 `if_begin(cond, with_else)` / `else_begin()` / `if_end()`，生成
     `scf.if`（两端补 `scf.yield`，可嵌套）；`compile.py` 的收尾 `mlir-opt` 已有
     `--convert-scf-to-cf` / `--convert-cf-to-llvm`，`scf.if` 落成 LLVM 分支。
   - 条件必须是**已知标量的整数比较**：`compare_int`（signed eq/ne/lt/le/gt/ge）
     加 `bool_and`/`bool_or`/`bool_not`；操作数由 `_scalar_value` 求值，支持标量
     参数、program id、循环变量，以及除以/取模正常数（`ceildiv` 的 `>>` 形式也已
     处理）。裸整数条件按 `!= 0` 处理；浮点条件需要先物化成 tile mask，明确拒绝。
   - `--tx81-insert-barrier` 递归进入 `scf.if`：进入分支前若有 pending async 组先
     drain（插在 `scf.if` 之前），两个分支各自按直线代码分析，分支末尾仍有 pending
     时在该分支的 terminator 前插一道 barrier，保证 join 之后安全。报告里新增
     `branch-syncs` 计数。
   - `XtaToTx81` 的常量创建已经统一锚定在各自 op 的 insertion point（循环支持时
     一并修复），因此分支内 lowering 不会把 SSA 值留在兄弟 region。
   - 设备覆盖：guarded copy、if/else、`ceildiv` 条件、运行期循环内的 `if`
     （`test_dynamic_if_guards_a_copy` 等 5 个用例）。
3. **`T.Parallel` 内的元素级条件（同日）**
   - lane 相关的条件（如 `j < 32`、`j <= i`）改写成**一个** `Select` 化的 store：
     false lane 读同一位置上该 buffer 的旧值，保持 K22 的单 store 不变量；
   - 条件里的循环下标本身不是数据，`_eval_operand` 现在把并行循环变量物化成
     `[0, 1, ..., extent-1]` 的索引 ramp（fill 1 + cumsum − 1），并按轴返回
     full/inner/outer/general 广播操作数；二维外轴、三维中间轴都有设备用例；
   - 条件不引用循环变量时是整块均匀的，直接退化为语句级 `scf.if`（无需 ramp）；
   - 两个分支写**不同** buffer 的 if/else 仍明确报错（需要为每个分支构造反向
     谓词，留待下一步）；同一 `T.Parallel` 内的普通多 store 与元素级
     `T.atomic_add/max/min` 已支持——每个 store 是一次按源码顺序的 elementwise
     pass，atomic 在循环nest 覆盖整个目标 buffer 时复用 tile atomic 原语。

### 5.3 Phase 3：不在本任务范围

动态 shape、`T.Persistent`、varlen/paged 的运行期索引。这些是 attention/MoE
完整解锁的另一半，需要单独排期。

### 5.4 改动清单

| 文件 | 改动 |
| --- | --- |
| `src/tsingmicro/dialect/XtaAttrs.td` | 新增比较/逻辑 kind 或 `CompareKind` |
| `src/tsingmicro/dialect/XtaOps.td` | 扩展 `elementwise` 或新增 `compare`/`select` op |
| `src/tsingmicro/dialect/XtaDialect.cpp` | 新 op 的 verifier |
| `src/tsingmicro/builder/TileBuilder.{h,cpp}` | 新 op 的 builder 方法（C++ 扩展需重编） |
| `include/tx81/Dialect/IR/Tx81Ops.td` | relation / logic op |
| `lib/Conversion/XtaToTx81/XtaToTx81.cpp` | Xta -> tx81 映射 |
| `lib/Conversion/Tx81ToLLVM/Tx81ToLLVM.cpp` | tx81 -> LLVM/CRT 调用 |
| `emit/emitter.py` | 表达式识别、if 的常量折叠与动态分支 |
| `lib/Transforms/InsertBarrier.cpp` | 动态分支下的保守 barrier（Phase 2） |
| `codegen.py` / `compile.py` | pass 列表与 scf 转换（Phase 2） |
| `tileops_tsm/support.py` | 拒绝原因表随实现更新 |
| `testing/tileops_tsm/`、`src/tsingmicro/test/` | 回归用例 |

路径省略了 `tilelang/tsingmicro/` 前缀的是后端包内相对路径。

## 6. 风险与待确认

| 风险 | 说明 |
| --- | --- |
| Bool 输出编码未知 | `__Bool*` 是逐元素 i8 还是位打包；决定 select/reduce/`Count` 的接法 |
| NaN/inf 语义 | 比较是否遵循 IEEE；`isnan/isinf` 能否由比较组合得到 |
| 逐 lane select 原语 | `__MaskMove` 的 mask 是标量；若没有谓词指令，select 只能是算术组合，且要保证 mask 精确为 0/1、注意 f16 舍入 |
| 整数/位运算 | 经验上 tx81 的整数逐元素走 f32；logic 对整数 format 的支持需设备验证 |
| barrier / 异步 | 动态 `if` 与 gap op、barrier pass 的交互是最大不确定性 |
| JIT 缓存键 | 新增 pass 选项/环境变量必须进入缓存键；C2 已记录过"复用旧 kernel 静默算错"的教训 |
| 构建 | Xta/builder/tx81 的 C++ 改动要重编 `build/`；CRT 改动要重编 `build-tsm-opt/crt/lib/libvr.a` |

## 7. 探针与复现

新增两个纯调试脚本（未提交产品代码）：

- `dev_dbg/tileops_tsm/probe_select_if.py`：编译四类最小 kernel，打印当前边界；
- `dev_dbg/tileops_tsm/probe_select_tir.py`：打印三元式与 `T.if_then_else`
  归一化后的 TIR。

Phase 1 实现后新增两个探针：

- `dev_dbg/tileops_tsm/probe_compare_compile.py`：18 个（6 谓词 × 3 dtype）
  比较 kernel 的主机侧编译，全部通过；
- `dev_dbg/tileops_tsm/probe_compare_semantics.py`：设备侧语义，输出
  `bytes=[0, 1]` 且与 torch 的 81 组边界值组合零分歧（f16/bf16/f32 均如此）。

Phase 2 实现后新增：

- `dev_dbg/tileops_tsm/probe_statement_if.py`：dynamic-if / dynamic-if-else /
  static-if 三个 kernel；前两者输出 `arith.cmpi` + `scf.if`，static-if 折叠后
  MLIR 中没有控制流。

TileOPs 侧的 workload 结果（2026-11-23，设备 24）：

| 算子 | pass | refused |
| --- | --- | --- |
| Eq / Ne / Lt / Le / Gt / Ge | 8/7/7/7/7/7 | 各 6 |
| Where | 5 | 3（0-dim 操作数） |
| MaskedFillScalar | 5 | 3（mask 为 middle broadcast） |
| MaskedFillTensor | 0 | 1（0-dim fill value） |

剩余的 refused 都归因于两个既有缺口，而不是比较本身：0-dim 标量操作数需要
运行期标量广播；同时作用在末轴与非前导轴的广播（`[8,1,1,512]` →
`[8,16,512,512]`）无法用行/内向量承载。

2026-11-24 广播补全后：middle-axis（`[256,1,1]` → `[16,256,56,56]`）、
压缩后的 unit 轴（`[1,4096]` → `[1024,4096]`）与多轴后缀（`[512,512]` →
`[8,16,512,512]`）都已支持；上面表中 Gt 的 6 条 refused 全部转为 pass
（13/13）。同日补上 axis-0 的 axes 形状（`[8,1,1,512]` → `[8,16,512,512]`，
内核增加第三个 grid 轴固定 axis-0 坐标，每块读一条内向量切片），
MaskedFillScalar 的 3 条 refused 也随之转为 pass（8/8）。剩下的只有 0-dim
标量操作数与“中间轴 + 末轴”的非连续形状。

```bash
source tsm_env_setup.sh
export PYTHONPATH=$PWD:$PYTHONPATH
python3 dev_dbg/tileops_tsm/probe_select_if.py
python3 dev_dbg/tileops_tsm/probe_select_tir.py
```

2026-11-23 的实测输出（节选）：

```text
select-expression: EmitError: T2 emitter does not support elementwise expression Call
compare-store: EmitError: T2 emitter does not support elementwise expression LT
dynamic-if-single-store: EmitError: T2 emitter supports one BufferStore per T.Parallel loop
dynamic-if: EmitError: T2 emitter supports one BufferStore per T.Parallel loop
static-if: EmitError: T1 emitter does not support TIRX node IfThenElse
```

2026-11-26（Phase 2 之后）的 `probe_statement_if.py`：

```text
dynamic-if:       arith.cmpi sgt + scf.if
dynamic-if-else:  arith.cmpi sgt + scf.if（带 else 区）
static-if:        折叠，MLIR 中没有 scf.if
```

同日的 `probe_select_if.py` 五个最小 kernel 现在全部 `compiled`（原先是
`T2 emitter does not support ...` / `T1 ... IfThenElse`）。
`probe_parallel_if_tir.py` 打印 `T.Parallel` 内 `if` 的 TIR 形状：
条件为 `LT j < 32`，分支是同一个 buffer 的 `BufferStore`。

manifest 覆盖统计可通过 `tileops_tsm.support.matrix()` 复现；它按 manifest 的
`status == implemented` 逐算子给出 served/refused 与拒绝码。

## 8. 参考

- [`tsm_mlir_tx81_backlog.md`](tsm_mlir_tx81_backlog.md)：B1（`if` 分支）、
  B2（多 store）与 K22/K44 的登记
- [`tsm_mlir_tx81_progress.md`](tsm_mlir_tx81_progress.md)：K 表
- [`tsm_mlir_tx81_pipeline.md`](tsm_mlir_tx81_pipeline.md)：流水线与
  barrier/异步模型的现状
- [`tsm_mlir_tx81_barrier_sync.md`](tsm_mlir_tx81_barrier_sync.md)：barrier
  规则与给厂商的问题清单
- [`tileops_tsm.md`](tileops_tsm.md)：已服务算子与现有绕过方式
- `tileops_tsm/support.py`：拒绝码与原因表
