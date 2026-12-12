# Part 1, Step 6: +Alpha Directory

This directory contains our five alpha optimizations, organized into individual feature folders, our final unified core, and an intermediate milestone snapshot.

## Folder Structure

* **`alpha1/` — Reconfigurable WS/OS Dataflow:** Switches the $8\times8$ systolic array between Weight-Stationary and Output-Stationary modes (`inst[34]`, `ififo.v`). Corresponds to the **Alpha 1 (WS/OS)** FPGA mapping column in Table 1 of the report.
* **`alpha2/` — On-the-Fly PSUM Accumulation + Windowed Reads:** Adds the $16\times128$-bit `psum_acc.v` buffer and `xmem_agen.v` windowed address generator (`inst[40:35]`, `inst[44]`).
* **`alpha3/` — SFU Requantization (Minor Alpha 1):** Configurable $(M, S, q_{2b})$ integer requantizer in `sfp.v` (`inst[42]`) to output next-layer 4-bit/2-bit codes directly.
* **`alpha4/` — Zero-Activation & Zero-Weight Gating (Minor Alpha 2):** Suppresses redundant operand-register loads and MAC/accumulator updates in `mac_tile.v` on zero inputs (`inst[41]`).
* **`alpha5/` — 2-bit / 4-bit Activation Mode (Minor Alpha 3):** Dual-weight PE storage and split $2\times4$ multiply (`inst[43]`), doubling input channels processed per pass.
* **`alpha1-5(Final)/` — Final Unified Core:** Integrates all five alphas into a single 45-bit instruction core (with `software/` and both the VGG16-file and supplemental random testbenches). Corresponds to the **Final (all alphas)** FPGA mapping column in Table 1 of the report.
* **`supplement/` — Intermediate Snapshot (Alphas 1, 2, and 4):** Contains the cumulative RTL checkpoint representing what we had completed on the day of our poster presentation, combining Alpha 1 (WS/OS), Alpha 2 (partial—`psum_acc.v` only, prior to adding `xmem_agen.v`), and Alpha 4 (zero gating).

## Note on Report FPGA Mapping (Table 1)

The **3rd FPGA mapping column** in Table 1 of the final report and the 3rd table of the FPGA mapping report (**Alphas 1+2+gating**: `82.09 MHz` Fmax, `315.54 mW` core dynamic power, `28,858` LEs, `16,570` registers) was synthesized from this presentation-day **`alpha 1,2,4`** snapshot located in the `supplement/` folder.