# Alpha 4: Zero-Activation and Zero-Weight Gating

**Status:** In progress during the poster presentation; implementation completed after the presentation.

**Before the presentation:** the base RTL and verification were complete for zero-activation gating.

**After the presentation:** the alpha was expanded to zero-weight gating as well. A MAC is now skipped when either its activation or its weight is zero.

Built on `Part1_Vanilla/hardware/verilog`.

## Idea

After ReLU most activations are zero, and some weights are zero too. Each PE detects these and skips the MAC: it bypasses the add and, for a zero activation, also avoids writing the operand register. Switching activity drops while results and timing stay the same.

## Type

Hardware (RTL).

## Files

* **`software/`:** none. The alpha uses the exported VGG16 `features[27]` layer files from Part 1.
* **`hardware/verilog/`:**
  * the RTL (14 files) and the testbench `alpha4_tb.v`;
  * this README.
* **`hardware/sim/`:**
  * `filelist`;
  * `activation.txt`, `weight.txt`, `out.txt`.

### Changes from Part1_Vanilla

| File | Change |
| :--- | :--- |
| `mac_tile.v` | New input `zg_en`. New registers `zero_q` (held activation is 0) and `wz_q` (weight is 0, captured with `b_q`).<br>`gate_in = zg_en & execute & (in_w == 0)` and `a_q` write enable `= (load \| execute) & ~gate_in`.<br>`skip = zero_q \| (zg_en & wz_q)`, with `out_e = zero_q ? 0 : a_q` and `out_s = skip ? c_q : a*b + c`. |
| `mac_row.v`, `mac_array.v` | New input `zg_en`, passed to every tile. |
| `corelet.v` | `inst[44:0]`. Decodes `zg_en = inst[41]` and passes it to `mac_array`. |
| `core.v` | `inst[44:0]`. |

Unchanged: `mac.v`, `sfp.v`, `l0.v`, `ofifo.v`, `fifo_*.v`, `sram_32b_w2048.v`.

## Design

With `zg_en` set:
* **Zero activation:** the activation is not written into `a_q`, so the register and the multiplier input do not switch. `zero_q` is set instead, which forwards 0 east (`out_e = 0`) and bypasses the add (`out_s = c_q`). Weights passing through during the load phase are never gated.
* **Zero weight:** `wz_q` is captured with the weight during the load. Its MACs are also bypassed (`out_s = c_q`), but `a_q` and `out_e` still carry the real activation for the PEs further east.

With `zg_en = 0` the tile behaves exactly like the vanilla one.

### Instruction bits (`inst` widened from `[33:0]` to `[44:0]`)

| Bit | Name | Function |
| :--- | :--- | :--- |
| `[41]` | `zg_en` | Enable zero gating in the MAC array |

`inst[44:42]` and `inst[40:34]` are unused. They keep the same positions as in the unified core (`alpha1-5(Final)`).

## Verification: `alpha4_tb.v`

The testbench verifies two layers, with gating off and on for each:

| Layer | Source |
| :--- | :--- |
| **files** | `activation.txt`, `weight.txt` and `out.txt` in `sim/` (VGG16 `features[27]`) |
| **rand-4b** | A seeded random layer (`+SEED=<n>`, default 284). 8 channels, zero border. About half the activations are 0. Weights are −8..7, with about a quarter forced to 0. That gives far more zero weights than the model layer, so weight-only skips are frequent. Its golden values come from the TB's conv. |

| Run | Layer | Schedule |
| :--- | :--- | :--- |
| 0 / 2 | files / rand-4b | WS baseline, gating off |
| 1 / 3 | files / rand-4b | WS baseline, gating on |

**Checks:**
* The TB's golden conv matches `out.txt` (files layer).
* Every PMEM write and every SFU output is correct, in all runs.
* `ZG ERROR`: a gated MAC outputs `out_e = 0` and holds `a_q`.
* `ZW ERROR`: a weight-only skip replaces a product that really is 0, and `out_s = c_q`.
* Exact counts of MAC operations, gated MACs and skipped MACs, predicted from the layer's zero pattern.
* Gating on vs off gives the same cycles, the same PMEM traffic and identical outputs, with exactly `gated` fewer `a_q` loads.

## How to run

```bash
cd alpha4/hardware/sim
iveri filelist
irun
```

To use another random seed: `irun +SEED=7`.

## Results

* **Verification:** `alpha4_tb PASSED`, 0 errors in 47,220 checks (seed 284).
  * Seeds 1, 7, 2026 and 99991 also pass.
  * Gating on and off give identical outputs on both layers.
* **Fault injection:** 4 injected RTL bugs, and the testbench fails on every one:
  * gating also in the load phase;
  * weight gating missing;
  * `out_e` not zeroed;
  * a wrong zero-weight detector.
* **Activity (gating on vs off):** cycles stay at 2,104 and PMEM traffic is unchanged.

| | files | rand-4b |
| :--- | ---: | ---: |
| Zero activation lanes | 243 / 288 | 227 / 288 |
| Zero weights | 104 / 576 | 162 / 576 |
| Activation-gated MACs (of 20,736) | 17,496 (84.4%) | 16,344 (78.8%) |
| Skipped MACs (activation or weight zero) | 18,049 (87.0%) | 17,565 (84.7%) |
| … of which weight-zero only | 553 | 1,221 |
| `a_q` register loads | 27,360 → 9,864 (−63.9%) | 27,360 → 11,016 (−59.7%) |
| Multiplier input toggles | 20,078 → 12,269 (−38.9%) | 28,978 → 15,663 (−45.9%) |
