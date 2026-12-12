# Alphas 1, 2, and 4 (WS/OS + On-the-Fly PSUM + Zero-Activation Gating)

Cumulative RTL milestone combining **Alpha 1** (reconfigurable WS/OS dataflow), **Alpha 2 (partial)** (on-the-fly partial-sum accumulation), and **Alpha 4 / Minor Alpha 2** (zero-activation gating).

* **Idea:** Adds an Output-Stationary (OS) dataflow mode (`ififo.v`) and an on-the-fly $16 \times 128$-bit partial-sum accumulator (`psum_acc.v`) to cut cycle count and PMEM traffic, along with zero-activation gating in `mac_tile.v` to suppress redundant operand-register loads and MAC updates on post-ReLU zeros.
  * *Note on Alpha 2:* Alpha 2 is **incomplete** in this intermediate snapshot because the hardware windowed-read address generator (`xmem_agen.v`) is not yet implemented here—only on-the-fly accumulation (`psum_acc.v`) is included, while windowed XMEM addressing is handled by the testbench. The complete Alpha 2 implementation (with `xmem_agen.v`) is in `alpha1-5(Final)/`.
* **Type:** Hardware (RTL).
* **Files:**
  * `software/`: None (uses the exported 4-bit VGG16 `features[27]` layer files from Part 1).
  * `hardware/verilog/`: 17 Verilog source and testbench files (`core_alphas_1_2_tb.v`, `core.v`, `corelet.v`, `mac_array.v`, `mac_row.v`, `mac_tile.v`, `mac.v`, `l0.v`, `ififo.v`, `ofifo.v`, `psum_acc.v`, `sfp.v`, `sram_32b_w2048.v`, `fifo_depth64.v`, `fifo_mux_2_1.v`, `fifo_mux_8_1.v`, `fifo_mux_16_1.v`).
  * `hardware/sim/`: `filelist` and simulation data files.
* **How to run:**
  ```bash
  cd hardware/sim
  iveri filelist
  irun
  ```

---

## Results

### Verification & Simulation (`features[27]` Layer)
* **Verification:** **PASS** with **0 errors** against the golden model.
* **Cycle Count (OS Mode):** **801 cycles** (vs. 2,104 cycles for Base WS, **−62%**).
* **PMEM Traffic (Alpha 2):** Reduced from **468 to 32 accesses (−93%)**.
* **Sparsity Gating (Alpha 4):** On 74–84% post-ReLU zero activations, operand-register loads drop by **~64%** and OS `c_q` writes drop from **9,216 to 1,942 (−79%)**.
