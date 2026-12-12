# Alpha 3: SFU Requantization

**Status:** In progress during the poster presentation; implementation completed after the presentation.

Built on `Part1_Vanilla/hardware/verilog`.

## Idea

The SFU converts each finished 16-bit output directly into the next layer's 4-bit (or 2-bit) activation code, using an integer scale `M / 2^S` with rounding and clamping. The next layer's input can then be written straight from the accelerator, without a round trip through software.

## Type

Hardware (RTL) and software. The notebook extracts M and S from the trained model.

## Files

* **`software/`:**
  * **`Alpha3_SFU_Requant.ipynb`** (and its PDF export): the VGG16 quantization notebook plus two requant cells. They compute M and S from the trained scales, using the largest S that keeps M ≤ 255, and the model's next-layer 4-bit codes.
  * **`requant_extracted_values/`:** the notebook's output.
    * `requant.txt`: config word `{q2b, S, M}`, here M 171, S 9.
    * `out_requant.txt`: the model's 4-bit codes.
  * **`generated_files/`:** the notebook's `activation.txt`, `weight.txt` and `out.txt` exports.
  * **`models/`, `data/`, `result/`:** what the notebook needs to run. The dataset and checkpoint are Git LFS files.
* **`hardware/verilog/`:**
  * the RTL (14 files) and the testbench `alpha3_tb.v`;
  * this README.
* **`hardware/sim/`:**
  * `filelist`;
  * `activation.txt`, `weight.txt`, `out.txt`;
  * `requant.txt` and `out_requant.txt`, copied from `software/requant_extracted_values/`.

### Changes from Part1_Vanilla

| File | Change |
| :--- | :--- |
| `sfp.v` | Adds a `bw` parameter and the ports `cfg_wr`, `cfg_in[13:0]` and `q_out`. Adds a config register (not reset) and, per lane, a 16b × 8b multiply, a round term `2^(S-1)`, a shift by S, and a clamp to 15 or 3. The accumulate + ReLU path (`out`) is unchanged. |
| `corelet.v` | `inst[44:0]`. Decodes `rq_cfg = inst[42]`. Connects `cfg_in = data_in[13:0]` (the XMEM read bus). New output `sfp_q_out`. |
| `core.v` | `inst[44:0]`. New output `sfp_q_out[31:0]` (8 lanes × 4-bit codes). |

Unchanged: the MAC array, `mac.v`, `l0.v`, `ofifo.v`, `fifo_*.v`, `sram_32b_w2048.v`.

## Design

`q = min((ReLU(psum) * M + 2^(S-1)) >> S, qmax)`, where `qmax` is 15, or 3 when `q2b = 1`.

`M` (8 bits), `S` (5 bits) and `q2b` form a 14-bit config word `{q2b, S, M}`. The controller writes it to XMEM, reads it back, and latches it into the SFU with `rq_cfg`. The register is not cleared by reset, so it survives the per-pixel SFU resets. `sfp_q_out` packs the 8 codes in the same layout as an activation word.

### Instruction bits (`inst` widened from `[33:0]` to `[44:0]`)

| Bit | Name | Function |
| :--- | :--- | :--- |
| `[42]` | `rq_cfg` | Load the requant config `{q2b, S, M} = XMEM Q[13:0]` into the SFU |

`inst[44:43]` and `inst[41:34]` are unused. They keep the same positions as in the unified core (`alpha1-5(Final)`).

## Verification: `alpha3_tb.v`

The testbench verifies two layers:

| Layer | Data | Requant config and model codes |
| :--- | :--- | :--- |
| **files** | `activation.txt`, `weight.txt`, `out.txt` in `sim/` | `requant.txt`, exported by the notebook (M 171, S 9). Model codes from `out_requant.txt`. |
| **rand-4b** | Seeded random layer (`+SEED=<n>`, default 284): 8 channels, zero border, about half the activations 0, weights −8..7 with about a quarter 0 | Calibrated in the TB with the notebook's rule: ratio = 15 / largest output, then the largest S with M ≤ 255. Model codes from `min(round(ReLU · ratio), 15)`. |

**Runs:**
* **Run 0 (files) and run 1 (rand-4b):** the WS baseline schedule, with the config loaded through XMEM and `rq_cfg` before the SFU pass.
* **Sweep, after each run:** 11 built-in configs are re-applied to the same PMEM psums. They cover identity, the largest gain, S = 31, ratio 0.5 (rounding ties), mid ratios and 2-bit clamping.

**Checks:**
* The TB's golden conv matches `out.txt` (files layer).
* Every PMEM write is correct.
* `RQ ERROR`: the config register holds the loaded values after `rq_cfg`, and still holds them after the 16 SFU resets.
* `sfp_out` and the SFU accumulator are unchanged.
* Every `sfp_q_out` code equals the integer formula exactly.
* Every code is within 1 of the model's code.
* Every code of every sweep config is exact, on both layers.
* Exact traffic counts.

## How to run

**Software (optional, regenerates `requant.txt` / `out_requant.txt`):** open and run `software/Alpha3_SFU_Requant.ipynb`, then copy the two files from `software/requant_extracted_values/` into `hardware/sim/`.

**Hardware:**

```bash
cd alpha3/hardware/sim
iveri filelist
irun
```

To use another random seed: `irun +SEED=7`.

## Results

* **Verification:** `alpha3_tb PASSED`, 0 errors in 14,849 checks (seed 284). Seeds 1, 7, 2026 and 99991 also pass.
* **Fault injection:** 3 injected RTL bugs, and the testbench fails on every one:
  * no rounding term;
  * the 2-bit clamp ignored;
  * the config cleared by reset.
* **Requantization:**

| Layer | Config | Codes = formula | Differ from model | Sweep |
| :--- | :--- | ---: | ---: | ---: |
| files | M 171, S 9 (exported by the notebook) | 128 / 128 | 0 / 128 | 11 / 11 |
| rand-4b | M 168, S 12 (ratio 15/365) | 128 / 128 | 0 / 128 | 11 / 11 |

* **Cost:** each run takes 2,109 cycles, the baseline's 2,104 plus a one-time 5-cycle config load. The ReLU outputs (`sfp_out`) are unchanged.
