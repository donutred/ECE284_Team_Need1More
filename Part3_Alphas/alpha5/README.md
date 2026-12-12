# Alpha 5: 2-bit / 4-bit Activation Mode

**Status:** In progress during the poster presentation; implementation completed after the presentation.

Built on `Part1_Vanilla/hardware/verilog`.

## Idea

In 2-bit mode, each 4-bit activation lane carries two 2-bit activations from different input channels, and each PE holds two weights. One pass then covers 16 input channels instead of 8, which halves the kernel passes for 2-bit layers. 4-bit mode gives exactly the vanilla result.

## Type

Hardware (RTL).

## Files

* **`software/`:** none. The alpha uses the exported VGG16 `features[27]` layer files from Part 1; the 2-bit layers are built in the testbench.
* **`hardware/verilog/`:**
  * the RTL (14 files) and the testbench `alpha5_tb.v`;
  * this README.
* **`hardware/sim/`:**
  * `filelist`;
  * `activation.txt`, `weight.txt`, `out.txt`.

### Changes from Part1_Vanilla

| File | Change |
| :--- | :--- |
| `mac.v` | New inputs `b2` and `a2b`. The 4×4 multiply is split into two 2b × 4b multiplies: `product = a2b ? a_lo*b + a_hi*b2 : a_lo*b + (a_hi*b) << 2`. |
| `mac_tile.v` | New input `a2b`. New second weight register `b2_q` with its own load flag `load2_ready_q`: the first weight goes to `b_q`, the second to `b2_q`. The load is passed east only after both are held. |
| `mac_row.v`, `mac_array.v` | New input `a2b`, passed to every tile. |
| `corelet.v` | `inst[44:0]`. Decodes `a2b = inst[43]` and passes it to `mac_array`. |
| `core.v` | `inst[44:0]`. |

Unchanged: `sfp.v`, `l0.v`, `ofifo.v`, `fifo_*.v`, `sram_32b_w2048.v`.

## Design

* **Activations:** each lane holds `{a_hi, a_lo}`, two 2-bit activations from input channels r and r+8.
* **Weights:** during the load, each PE keeps the first weight that reaches it in `b_q` (channel r) and the second in `b2_q` (channel r+8). The weight load streams 16 words instead of 8.
* **MAC:** in 2-bit mode it computes `a_lo*b + a_hi*b2`. In 4-bit mode the same two multipliers compute `a_lo*b + (a_hi*b) << 2`, which equals `a*b`.

### Instruction bits (`inst` widened from `[33:0]` to `[44:0]`)

| Bit | Name | Function |
| :--- | :--- | :--- |
| `[43]` | `a2b` | 2-bit activation mode |

`inst[44]` and `inst[42:34]` are unused. They keep the same positions as in the unified core (`alpha1-5(Final)`).

## Verification: `alpha5_tb.v`

The testbench uses three layers:
* **Layer A, files:** `activation.txt`, `weight.txt` and `out.txt` in `sim/` (8 channels, 4-bit).
* **Layer B, files-2b:** a 16-channel 2-bit layer built from the same files.
  * Channels 0–7 hold the low 2 bits of each activation; channels 8–15 hold the high 2 bits.
  * The weights for channels 8–15 are the file weights rotated by one input channel, so each PE's two weights differ.
* **Layer C, rand-2b:** a seeded random 16-channel 2-bit layer (`+SEED=<n>`, default 284).
  * Activations are 0..3, with a zero border.
  * Weights are −8..7 with about a quarter 0, independent for every channel.
  * Its golden values come from the TB's conv.

| Run | Layer and mode |
| :--- | :--- |
| 0 | Layer A, 4-bit mode (`a2b = 0`): must match the vanilla result |
| 1 / 3 | Layer B / C, 4-bit mode, 2 passes of 8 channels (reference) |
| 2 / 4 | Layer B / C, 2-bit mode, 1 pass of 16 channels |

**Checks:**
* The TB's golden conv matches `out.txt` (layer A).
* `LOAD ERROR`: after every weight load, `b_q` (and `b2_q` in 2-bit mode) hold the right weights in every PE.
* Every PMEM write is correct.
* SFU outputs and accumulator are correct.
* Exact traffic counts.
* Runs 1 and 2, and runs 3 and 4, give identical outputs.

## How to run

```bash
cd alpha5/hardware/sim
iveri filelist
irun
```

To use another random seed: `irun +SEED=7`.

## Results

* **Verification:** `alpha5_tb PASSED`, 0 errors in 24,869 checks (seed 284).
  * Seeds 1, 7, 2026 and 99991 also pass.
  * 4-bit mode matches the vanilla result on the file layer.
  * 2-bit mode matches the 4-bit two-pass reference on all 128 outputs, for both 16-channel layers.
* **Fault injection:** 4 injected RTL bugs, and the testbench fails on every one:
  * `b2_q` never loaded;
  * the MAC ignores `b2`;
  * 2-bit mode keeps the 4-bit shift;
  * the load is passed east before `b2_q` is filled.
* **Performance (16-channel 2-bit layer):** the same for layers B and C.

| | 4-bit, 2 passes | 2-bit, 1 pass | Change |
| :--- | ---: | ---: | ---: |
| Cycles | 4,111 | 2,320 | −43.6% |
| kij passes | 18 | 9 | −50% |
| XMEM reads | 792 | 468 | −40.9% |
| PMEM writes / reads | 648 / 288 | 324 / 144 | −50% |

The saving is below 50% because the 2-bit weight load streams 16 words instead of 8.
