# TSM 设备异常触发行为记录

本文记录 2026-12-01 实现 `MoEPermuteAlignFwdOp` 期间，**实测会触发设备挂死 / 硬件异常**的
行为。每一条都附最小复现探针（`dev_dbg/tileops_tsm/`）与安全替代。遇到新的触发形态时追加。

严重性：一次挂死可能把 PCI 设备置入 **hw exception**，之后 `txGetDeviceCount()` 全局失败，
所有 txda 进程 core dump，只能重启容器/主机恢复。**任何疑似挂死的形态都不要在共享设备上试。**

## 1. 触发挂死 / 硬件异常的行为

| # | 行为 | 现象 | 最小复现 | 安全替代 |
| --- | --- | --- | --- | --- |
| H1 | `T.fill` 作用在**全局（DDR）** buffer | kernel 永不返回；kill 后设备可能进入 hw exception | `probe_scalar_store.py fill_only` | 由 host（`torch.full`）预填输出；或填 SPM tile 后 `copy_region` 写出 |
| H2 | SPM `T.fill`（Memset）后**紧接着**被 DMA 读取（whole `xta.copy` / WDMA） | 无 barrier 时挂死；加 `T.sync_threads()` 后不挂，但 DMA 读到的是**旧数据**（Memset 写的 SPM 对 DMA 不可见） | `probe_scalar_store.py fill_spm`、`probe_fill_sync.py` | 不用 `T.fill`；用 elementwise 写 SPM（引擎写对 DMA 可见），或 host 预填 |
| H3 | **1 元素 `T.fill` + count=1 `copy_1d`**（1 元素 whole `xta.copy`，或被前端折成 `BufferStore` 后发 count=1 `copy_1d` 的标量写） | 健康设备上挂死（`copy_const` Terminated）；两者尚未单独隔离，因此**都禁用** | `probe_scalar_store.py copy_const` | 单元素写改走 **count=1 `copy_region`（CT gather-scatter）**：`T.copy(one_buffer, DEST[index])`，`one_buffer` 是 1 元素 **Buffer**（不是 `one[0]`）；该形态已设备验证正确且不挂死 |
| H4 | 挂死后的设备状态 | dmesg: `ioctl cmd is denied due to hw exception occurred`、`HPGR: failed to exit low power`；`txGetDeviceCount()` 失败，所有进程 core dump | dmesg + `torch_txda.is_available()` | 重启容器/主机；无进程残留可清理 |
| H5 | 多次 kill 挂死进程 | 设备内存池泄漏：`failed to alloc pool[npu-normal] size[0x1800200000]`，即使名义空闲充足，新 kernel 也**分配失败**（表现为 launch 后输出完全不写，但不报错或报 malloc failed） | dmesg、`probe_align_dump.py` | 重启容器回收 pool；排查"输出没写"时先看 dmesg 是否分配失败 |
| H6 | 单个 kernel 运行时间过长（超过加速器 watchdog） | dmesg `xid=14 XID_AP_ERROR ... detail="AP Kernel Run Timeout" action="RETRY_REQ"`；随后 kill 掉 host 进程会让设备进入 hw exception（`ioctl cmd is denied`），`txGetDeviceCount()` 全局失败 | 2026-12-01 的 `MoEPermuteAlignFwdOp` T=4096（32768 路由、单 tile 两遍 + 逐路由 DMA） | 控制**单 tile** 的路由规模（`tileops_tsm` 的 permute-align 单 tile 以 4096 路由为上限，更大 shape 分给最多 16 个 tile，每 tile 仍 ≤ 4096）；**超时后不要在同一设备上反复重试或 kill**，直接重启容器 |

## 2. 已验证安全的行为

| 行为 | 证据 |
| --- | --- |
| 多元素 / 整块 `T.copy`（Rdma/Wdma），源为 Rdma 载入或 elementwise 写出的 SPM tile | `probe_scalar_store.py whole_copy`、`chunk_copy` |
| 运行期索引的**行** gather/scatter（`T.copy(H[IDX[i],0], row)`，行宽 ≥ 2） | `test_tsingmicro_jit.py::test_runtime_index_*` |
| 运行期索引的**单元素**写：1 元素 SPM buffer → `T.copy(one, DEST[runtime_index])`（count=1 copy_region / CT） | `probe_count_one_write.py`、`probe_scatter_rt.py` |
| 引擎 elementwise 写出的 SPM 被后续 DMA 读取 | `whole_copy`（Rdma + elementwise add + Wdma 写出） |
| 在 CPU 读 SPM 标量前加 `T.sync_threads()`（`__Barrier` → `RcsWaitfinish`），且在 `T.copy(DDR→SPM)` 之后 | `probe_scatter_rt.py`（索引表先 RDMA 落地、barrier、再 CPU 读） |

## 3. 安全配方（写新 kernel 时遵守）

- **禁止** `T.fill`：全局 fill 挂死；SPM fill + DMA 读不回。常量 tile 用 elementwise 生成，
  sentinel 由 host `torch.full` 预填。
- **禁止** 单元素 `copy_1d` / 1 元素 whole `xta.copy`。单元素写用 1 元素 **buffer** 作源的
  `copy_region`。
- `T.copy(x[0], DEST)` 这种源写成 `x[0]`（BufferLoad）的形式会被前端折成 `BufferStore`，
  不要再给 emitter 加"标量 store → copy_1d"的路径（已回滚，见 commit 记录）。
- 索引表先 DMA 到 SPM 后，CPU 读之前加 `T.sync_threads()`。
- 任何新形态先在**单个可牺牲设备**上带短 timeout 验证；出现挂死立即停止，不要继续在同一设备试。
- 排查"输出没写"时先看 dmesg：`failed to alloc pool` 表示内存池耗尽而非逻辑错误。

## 4. 恢复步骤

1. 确认无残留进程（`ps` 不应有 D 状态 python）。
2. 宿主机重启容器（`docker restart <container>`）最稳妥；单函数 PCI reset 未必恢复固件/RTOS。
3. 恢复后先用 `torch.arange(8, device="txda")` + `synchronize()` 确认 `txGetDeviceCount()` 正常。
