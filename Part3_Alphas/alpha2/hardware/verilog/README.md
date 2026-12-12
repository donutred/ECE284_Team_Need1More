# Alpha 2: On-the-Fly PSUM Accumulation with Windowed XMEM Reads

**Status:** In progress during the poster presentation; implementation completed after the presentation.

**Before the presentation:** the base RTL and verification were complete for OFIFO psum mapping. All 36 input pixels were still executed for each kernel offset, and `psum_acc` mapped each OFIFO psum to its output pixel, keeping the 16 useful ones and dropping the other 20.

**After the presentation:** the alpha was expanded to windowed XMEM addressing. The hardware `xmem_agen` now fetches only the 16 input pixels each kernel offset needs. That removed the mapping logic from `psum_acc`, and also cut XMEM reads, OFIFO writes and cycles.

Built on `Part1_Vanilla/hardware/verilog`.

## Idea

For each kernel offset, only the 16 input pixels that contribute to an output are read from XMEM. Their addresses come from a hardware address generator, `xmem_agen`. Each partial sum is added into a 16-entry on-chip buffer (`psum_acc`) as soon as it leaves the OFIFO, so PMEM is written once, with the 16 finished outputs, instead of 324 per-kij psum rows.

## Type

Hardware (RTL).

## Files

* **`software/`:** none. The alpha uses the exported VGG16 `features[27]` layer files from Part 1.
* **`hardware/verilog/`:**
  * the RTL (16 files) and the testbench `alpha2_tb.v`;
  * this README.
* **`hardware/sim/`:**
  * `filelist`;
  * `activation.txt`, `weight.txt`, `out.txt`.

### Changes from Part1_Vanilla

| File | Change |
| :--- | :--- |
| `core.v` | `inst[44:0]`. Adds an `xmem_agen` instance and a 2:1 mux on the XMEM address: `xmem_addr = win_rd ? agen_addr : A_xmem`. |
| `corelet.v` | `inst[44:0]`. Decodes `otf_en`, `acc_wb` and `kij`. `acc_pop = otf_en & ofifo_valid` drives the new OFIFO `pop` port. Adds a `psum_acc` instance. PMEM data mux: `data_out = acc_wb ? psum_acc read : ofifo_out`. |
| `ofifo.v` | New `pop` input, an unregistered read for auto-drain: each FIFO lane reads on `rd_en \| pop`. |
| `xmem_agen.v` | **New.** Two 2-bit counters (ox, oy) that advance on each windowed read, plus a kij → (ki, kj) decode. Output: `addr = base + (oy+ki)*6 + (ox+kj)`. |
| `psum_acc.v` | **New.** 16 × 128-bit buffer with a pop counter `o_q`. On each pop: `buf[o_q] <= (kij == 0) ? row : buf[o_q] + row`. Read port for the write-back. |

Unchanged: `mac_array.v`, `mac_row.v`, `mac_tile.v`, `mac.v`, `sfp.v`, `l0.v`, `fifo_*.v`, `sram_32b_w2048.v`.

## Design

In the baseline, every kernel offset (kij) streams all 36 input pixels and writes all 36 psum rows to PMEM. 20 of those 36 rows never reach an output. With Alpha 2:
1. The weights for the kij are loaded as usual. `kij` is held on `inst[40:37]`.
2. With `win_rd` set and `A_xmem` held at the activation base, `xmem_agen` issues 16 reads, `base + (oy+ki)*6 + (ox+kj)`, in output order `o = 0..15`.
3. The array computes the 16 psum rows. With `otf_en` set, each row is popped from the OFIFO as soon as all 8 lanes hold it.
4. `psum_acc` adds each row into `buf[o_q]` (overwriting it for kij 0), and `o_q` counts the pops.
5. After the last kij, 16 write-back cycles with `acc_wb` set copy `buf[0..15]` into PMEM. The SFU then reads one word per output.

### Instruction bits (`inst` widened from `[33:0]` to `[44:0]`)

| Bit(s) | Name | Function |
| :--- | :--- | :--- |
| `[44]` | `win_rd` | XMEM read address comes from `xmem_agen` (`A_xmem` holds the base) |
| `[40:37]` | `kij` | Kernel offset of the current pass (`xmem_agen` and `psum_acc`) |
| `[36]` | `acc_wb` | PMEM write data comes from `psum_acc[A_pmem[3:0]]` instead of the OFIFO |
| `[35]` | `otf_en` | Pop the OFIFO into `psum_acc` automatically |

`inst[43:41]` and `inst[34]` are unused. They keep the same positions as in the unified core (`alpha1-5(Final)`).

## Verification: `alpha2_tb.v`

The testbench verifies two layers, and runs both schedules on each:

| Layer | Source |
| :--- | :--- |
| **files** | `activation.txt`, `weight.txt` and `out.txt` in `sim/` (VGG16 `features[27]`) |
| **rand-4b** | A seeded random layer (`+SEED=<n>`, default 284). 8 channels, zero border. About half the activations are 0 and the rest 0..15. Weights are −8..7, with about a quarter 0. Its golden values come from the TB's conv. |

| Run | Layer | Schedule |
| :--- | :--- | :--- |
| 0 / 2 | files / rand-4b | WS baseline (Alpha 2 off) |
| 1 / 3 | files / rand-4b | WS Alpha 2, with activations at XMEM base 100 so the agen `base` input is exercised |

**Checks:**
* The TB's golden conv matches `out.txt` (files layer).
* Every PMEM write is correct.
* `AGEN ERROR`: every generated XMEM address.
* `A2 MAP ERROR`: `o_idx` equals the pop number.
* `A2 POP ERROR`: every popped row.
* `A2 BUF ERROR`: the buffer after every kij.
* SFU outputs and accumulator.
* Exact XMEM, OFIFO and PMEM counts.
* The two runs of each layer give identical outputs.

## How to run

```bash
cd alpha2/hardware/sim
iveri filelist
irun
```

To use another random seed: `irun +SEED=7`.

## Results

* **Verification:** `alpha2_tb PASSED`, 0 errors in 11,840 checks (seed 284).
  * Seeds 1, 7, 2026 and 99991 also pass.
  * Alpha 2 output matches the baseline on all 128 outputs, for both layers.
* **Fault injection:** 5 injected RTL bugs, and the testbench fails on every one:
  * the agen ignores kij;
  * the agen ignores base;
  * the address mux ignores `win_rd`;
  * `psum_acc` overwrites on the wrong kij;
  * the pop counter is never reset.
* **Performance:** the same for both layers, because the traffic depends only on the schedule:

| | Baseline | Alpha 2 | Change |
| :--- | ---: | ---: | ---: |
| Cycles | 2,104 | 1,265 | −39.9% |
| XMEM reads | 396 | 216 | −45.5% |
| OFIFO writes | 324 | 144 | −55.6% |
| PMEM writes / reads | 324 / 144 | 16 / 16 | 468 → 32 accesses (−93.2%) |
