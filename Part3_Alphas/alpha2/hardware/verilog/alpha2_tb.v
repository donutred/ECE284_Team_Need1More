// alpha2_tb.v -- self-checking testbench for Alpha 2 only:
//   on-the-fly psum accumulation (psum_acc.v) with windowed XMEM reads (xmem_agen.v)
//
// Stimulus
//   files    activation.txt / weight.txt / out.txt in hardware/sim (VGG16 features[27],
//            8 -> 8 channels, 3x3, 6x6 padded input, 4x4 output). +ACT= +WGT= +OUT=
//   rand-4b  seeded random layer (+SEED=<n>, default 284): 8 channels, zero border,
//            about half the activations 0, weights -8..7 with about a quarter 0.
//            Golden = the TB's conv.
//
// Runs (on each layer)
//   0 / 2  WS baseline (alpha 2 off: otf_en = win_rd = acc_wb = 0) -- the vanilla schedule:
//          36 pixels per kij, every psum row written to PMEM, SFU adds 9 words per output.
//   1 / 3  WS alpha 2: per kij only the 16 window pixels are read (win_rd = 1, addresses
//          from xmem_agen, activations at XMEM base 100), every OFIFO row is popped into
//          psum_acc, and the 16 finished outputs are written to PMEM once (acc_wb).
//
// Checks
//   * golden model (TB conv) == out.txt before any hardware check
//   * every PMEM write: baseline -> per-kij psum; alpha 2 -> finished output
//   * AGEN ERROR     every windowed XMEM read address == base + nij_of(o, kij)
//   * A2 MAP ERROR   psum_acc o_idx == pop number
//   * A2 POP ERROR   every popped OFIFO row == golden psum of (kij, nij_of(o, kij))
//   * A2 BUF ERROR   after each kij the buffer holds the running sum over kij' <= kij
//   * 16 pops per kij, OFIFO empty after each kij, no PMEM writes during compute
//   * SFU outputs (ReLU) and the SFU accumulator (pre-ReLU) == golden, for both runs
//   * exact XMEM-read, OFIFO-write, PMEM-write, PMEM-read and generated-address counts
//   * the two runs of each layer give identical outputs
`timescale 1ns/1ps

module alpha2_tb;

parameter bw       = 4;
parameter psum_bw  = 16;
parameter len_kij  = 9;
parameter len_onij = 16;
parameter col      = 8;
parameter row      = 8;
parameter len_nij  = 36;
parameter ni_dim   = 6;
parameter no_dim   = 4;
parameter k_dim    = 3;
parameter ICMAX    = 16;
parameter W_BASE   = 11'd1024;
parameter CFG_ADDR = 11'd2000;
parameter A2_BASE  = 100;
parameter NRUN     = 6;

reg clk   = 0;
reg reset = 1;

wire [44:0] inst_q;

reg [bw*row-1:0] D_xmem_q = 0;
reg CEN_xmem = 1, WEN_xmem = 1;  reg [10:0] A_xmem = 0;
reg CEN_xmem_q = 1, WEN_xmem_q = 1;  reg [10:0] A_xmem_q = 0;
reg CEN_pmem = 1, WEN_pmem = 1;  reg [10:0] A_pmem = 0;
reg CEN_pmem_q = 1, WEN_pmem_q = 1;  reg [10:0] A_pmem_q = 0;
reg ofifo_rd_q = 0, l0_rd_q = 0, l0_wr_q = 0, execute_q = 0, load_q = 0, acc_q = 0;

reg [bw*row-1:0] D_xmem = 0;
reg ofifo_rd = 0, l0_rd = 0, l0_wr = 0, execute = 0, load = 0, acc = 0;
reg otf_q = 0, acc_wb_q = 0, win_rd_q = 0;  reg [3:0] kij_q = 0;   // Alpha 2
reg otf = 0, acc_wb = 0, win_rd = 0;  reg [3:0] kij_i = 0;

wire ofifo_valid;
wire [col*psum_bw-1:0] sfp_out;

assign inst_q[44]    = win_rd_q;       // Alpha 2: windowed XMEM read (xmem_agen)
assign inst_q[43:41] = 3'b000;         // other alphas
assign inst_q[40:37] = kij_q;          // Alpha 2: kernel offset
assign inst_q[36]    = acc_wb_q;       // Alpha 2: PMEM D <- psum_acc
assign inst_q[35]    = otf_q;          // Alpha 2: auto-drain OFIFO into psum_acc
assign inst_q[34]    = 1'b0;           // alpha 1 (WS/OS) not in this core
assign inst_q[33]    = acc_q;
assign inst_q[32]    = CEN_pmem_q;
assign inst_q[31]    = WEN_pmem_q;
assign inst_q[30:20] = A_pmem_q;
assign inst_q[19]    = CEN_xmem_q;
assign inst_q[18]    = WEN_xmem_q;
assign inst_q[17:7]  = A_xmem_q;
assign inst_q[6]     = ofifo_rd_q;
assign inst_q[5:4]   = 2'b00;          // ififo (alpha 1 only)
assign inst_q[3]     = l0_rd_q;
assign inst_q[2]     = l0_wr_q;
assign inst_q[1]     = execute_q;
assign inst_q[0]     = load_q;

core #(.bw(bw), .psum_bw(psum_bw), .col(col), .row(row)) core_instance (
    .clk         (clk),
    .inst        (inst_q),
    .ofifo_valid (ofifo_valid),
    .D_xmem      (D_xmem_q),
    .sfp_out     (sfp_out),
    .reset       (reset));

always @(posedge clk) begin
    D_xmem_q   <= D_xmem;
    CEN_xmem_q <= CEN_xmem;
    WEN_xmem_q <= WEN_xmem;
    A_xmem_q   <= A_xmem;
    CEN_pmem_q <= CEN_pmem;
    WEN_pmem_q <= WEN_pmem;
    A_pmem_q   <= A_pmem;
    ofifo_rd_q <= ofifo_rd;
    l0_rd_q    <= l0_rd;
    l0_wr_q    <= l0_wr;
    execute_q  <= execute;
    load_q     <= load;
    acc_q      <= acc;
    win_rd_q   <= win_rd;
    otf_q      <= otf;
    acc_wb_q   <= acc_wb;
    kij_q      <= kij_i;
end

always #5 clk = ~clk;

// ---------------------------------------------------------------- dataset and golden model
integer icn;                                                   // input channels of the layer
reg        [bw-1:0] X [0:len_nij-1][0:ICMAX-1];                // X[nij][ic]
reg signed [bw-1:0] W [0:len_kij-1][0:col-1][0:ICMAX-1];       // W[kij][oc][ic]
integer psum_run [0:1][0:len_kij-1][0:len_nij-1][0:col-1];     // per tile: psum of each kij pass
integer raw_gold [0:len_onij-1][0:col-1];                      // conv output before ReLU
integer out_gold [0:len_onij-1][0:col-1];                      // ReLU(conv)
integer file_out [0:len_onij-1][0:col-1];                      // out.txt

// ---------------------------------------------------------------- run bookkeeping
reg [8*28-1:0] run_nm [0:NRUN-1];
reg     ran     [0:NRUN-1];
integer res_raw [0:NRUN-1][0:len_onij-1][0:col-1];
integer res_out [0:NRUN-1][0:len_onij-1][0:col-1];
integer run_cyc [0:NRUN-1], run_err [0:NRUN-1], run_xr [0:NRUN-1], run_ow [0:NRUN-1];
integer run_pw  [0:NRUN-1], run_pr  [0:NRUN-1];

integer errors, checks, file_mismatch, cyc, t0, err_base, run_id;
integer pmem_writes, pmem_reads, xmem_reads, ofifo_wrs;
integer t, i, j, n, r, c, kij, ic, o, s, a, tile, xv, wv, bad;
reg signed [psum_bw-1:0] got, expv;
reg [8*256-1:0] act_file, wgt_file, out_file;
reg     pm_final = 0;                   // PMEM writes hold finished outputs (not per-kij psums)
integer act_base = 0;                   // XMEM address of the activations

// SFU accumulator before ReLU, per lane
wire signed [psum_bw-1:0] sfp_raw [0:col-1];
genvar g;
generate
    for (g = 0; g < col; g = g + 1) begin : tap
        assign sfp_raw[g] = core_instance.corelet_instance.sfp_instance.sfp_lane[g].psum_q;
    end
endgenerate

initial cyc = 0;
always @(posedge clk) cyc = cyc + 1;

task tick; begin @(negedge clk); end endtask

task do_reset;
begin
    tick; reset = 1;
    repeat (10) tick;
    reset = 0;
    tick;
end
endtask

// input pixel that output pixel o_idx reads for kernel offset kij_idx
function integer nij_of(input integer o_idx, input integer kij_idx);
    nij_of = ((o_idx / no_dim) + (kij_idx / k_dim)) * ni_dim
           +  (o_idx % no_dim) + (kij_idx % k_dim);
endfunction

// activation word: 4-bit mode -> lane r = X[nij][tile*8 + r]
//                  2-bit mode -> lane r = {X[nij][r+8], X[nij][r]} (2 bits each)
function [row*bw-1:0] act_word(input integer nn, input integer tl, input integer m2);
    integer rr;
    begin
        act_word = 0;
        for (rr = 0; rr < row; rr = rr + 1)
            if (m2) act_word[rr*bw +: bw] = {X[nn][rr+8][1:0], X[nn][rr][1:0]};
            else    act_word[rr*bw +: bw] = X[nn][tl*8 + rr];
    end
endfunction

// weight word tt of kernel kk: 4-bit mode -> 8 words, word t = output channel t
//                              2-bit mode -> 16 words, word 2c = W[c][r], 2c+1 = W[c][r+8]
function [row*bw-1:0] wgt_word(input integer kk, input integer tt, input integer tl, input integer m2);
    integer rr;
    begin
        wgt_word = 0;
        for (rr = 0; rr < row; rr = rr + 1)
            if (m2) wgt_word[rr*bw +: bw] = W[kk][tt/2][rr + 8*(tt%2)];
            else    wgt_word[rr*bw +: bw] = W[kk][tt][tl*8 + rr];
    end
endfunction

// ---------------------------------------------------------------- file reader
// Reads up to `max` binary data lines (skipping '#' comment / blank lines) into
// file_buf (128b, narrower words right-aligned). Returns the number of lines read.
reg [127:0] file_buf [0:255];
reg [8*200-1:0] line;
integer fd, rc, nlines;
reg [127:0] val;

function [7:0] first_char(input [8*200-1:0] str);
    integer k;
    reg found;
    begin
        first_char = 0; found = 0;
        for (k = 199; k >= 0; k = k - 1)
            if (!found && str[k*8 +: 8] != 0 && str[k*8 +: 8] != " " &&
                str[k*8 +: 8] != "\t" && str[k*8 +: 8] != "\n" && str[k*8 +: 8] != "\r") begin
                first_char = str[k*8 +: 8]; found = 1;
            end
    end
endfunction

task read_bin_file(input [8*256-1:0] fname, input integer max, output integer count);
begin
    count = 0;
    fd = $fopen(fname, "r");
    if (fd == 0) begin
        $display("FATAL: cannot open %0s (run from hardware/sim)", fname);
        $finish;
    end
    while (!$feof(fd) && count < max) begin
        line = 0;
        rc = $fgets(line, fd);
        if (rc > 0 && first_char(line) != "#" && first_char(line) != 0) begin
            rc = $sscanf(line, "%b", val);
            if (rc == 1) begin
                file_buf[count] = val;
                count = count + 1;
            end
        end
    end
    $fclose(fd);
end
endtask

// activation.txt / weight.txt / out.txt -> X, W (8 input channels), file_out
task load_files;
begin
    if (!$value$plusargs("ACT=%s", act_file)) act_file = "activation.txt";
    if (!$value$plusargs("WGT=%s", wgt_file)) wgt_file = "weight.txt";
    if (!$value$plusargs("OUT=%s", out_file)) out_file = "out.txt";
    icn = row;

    read_bin_file(act_file, len_nij, nlines);
    if (nlines != len_nij) begin $display("FATAL: %0s has %0d data lines, expected %0d", act_file, nlines, len_nij); $finish; end
    for (n = 0; n < len_nij; n = n + 1)
        for (r = 0; r < row; r = r + 1)
            X[n][r] = file_buf[n][r*bw +: bw];

    read_bin_file(wgt_file, len_kij*col, nlines);
    if (nlines != len_kij*col) begin $display("FATAL: %0s has %0d data lines, expected %0d", wgt_file, nlines, len_kij*col); $finish; end
    for (kij = 0; kij < len_kij; kij = kij + 1)
        for (c = 0; c < col; c = c + 1)
            for (r = 0; r < row; r = r + 1)
                W[kij][c][r] = file_buf[kij*col + c][r*bw +: bw];

    read_bin_file(out_file, len_onij, nlines);
    if (nlines != len_onij) begin $display("FATAL: %0s has %0d data lines, expected %0d", out_file, nlines, len_onij); $finish; end
    for (o = 0; o < len_onij; o = o + 1)
        for (c = 0; c < col; c = c + 1) begin
            got = file_buf[o][c*psum_bw +: psum_bw];
            file_out[o][c] = got;
        end
end
endtask

// ---------------------------------------------------------------- seeded random layers
// +SEED=<n> (default 284). One $random sequence for the whole run.
integer seed, seed0;
task get_seed;
begin
    if (!$value$plusargs("SEED=%d", seed)) seed = 284;
    seed0 = seed;
end
endtask

function integer is_border(input integer nn);
    is_border = (nn / ni_dim == 0) || (nn / ni_dim == ni_dim-1) ||
                (nn % ni_dim == 0) || (nn % ni_dim == ni_dim-1);
endfunction

// "rand-4b": 8 input channels, 4-bit activations. Zero border (padding), about half
// of the interior activations 0, the rest 0..15; weights -8..7 with about a quarter
// forced to 0 (so both zero activations and zero weights are common).
task gen_rand4;
    integer v;
begin
    icn = row;
    for (n = 0; n < len_nij; n = n + 1)
        for (ic = 0; ic < ICMAX; ic = ic + 1) begin
            v = $random(seed);
            X[n][ic] = (ic >= row || is_border(n)) ? 0 : (v[8] ? v[3:0] : 0);
        end
    for (kij = 0; kij < len_kij; kij = kij + 1)
        for (c = 0; c < col; c = c + 1)
            for (ic = 0; ic < ICMAX; ic = ic + 1) begin
                v = $random(seed);
                W[kij][c][ic] = (ic >= row || v[9:8] == 0) ? 0 : v[3:0] - 8;
            end
end
endtask

// "rand-2b": 16 input channels, 2-bit activations 0..3 (zero border); weights -8..7
// with about a quarter forced to 0.
task gen_rand2;
    integer v;
begin
    icn = ICMAX;
    for (n = 0; n < len_nij; n = n + 1)
        for (ic = 0; ic < ICMAX; ic = ic + 1) begin
            v = $random(seed);
            X[n][ic] = is_border(n) ? 0 : (v & 3);
        end
    for (kij = 0; kij < len_kij; kij = kij + 1)
        for (c = 0; c < col; c = c + 1)
            for (ic = 0; ic < ICMAX; ic = ic + 1) begin
                v = $random(seed);
                W[kij][c][ic] = (v[9:8] == 0) ? 0 : v[3:0] - 8;
            end
end
endtask

// golden model: per-tile per-kij psums and the full conv over icn channels
// (nt = 1: one pass over all icn channels; nt = 2: channels 0-7 and 8-15)
task compute_golden(input integer nt);
    integer lo, hi;
begin
    for (tile = 0; tile < nt; tile = tile + 1) begin
        lo = (nt == 1) ? 0 : tile*row;
        hi = (nt == 1) ? icn : tile*row + row;
        for (kij = 0; kij < len_kij; kij = kij + 1)
            for (n = 0; n < len_nij; n = n + 1)
                for (c = 0; c < col; c = c + 1) begin
                    s = 0;
                    for (ic = lo; ic < hi; ic = ic + 1) begin
                        xv = X[n][ic]; wv = W[kij][c][ic];          // integers: signed multiply
                        s = s + xv * wv;
                    end
                    psum_run[tile][kij][n][c] = s;
                end
    end
    for (o = 0; o < len_onij; o = o + 1)
        for (c = 0; c < col; c = c + 1) begin
            s = 0;
            for (tile = 0; tile < nt; tile = tile + 1)
                for (kij = 0; kij < len_kij; kij = kij + 1)
                    s = s + psum_run[tile][kij][nij_of(o, kij)][c];
            raw_gold[o][c] = s;
            out_gold[o][c] = (s < 0) ? 0 : s;
        end
end
endtask

// the golden model must agree with the notebook's out.txt before any hardware check
task check_out_file;
begin
    file_mismatch = 0;
    for (o = 0; o < len_onij; o = o + 1)
        for (c = 0; c < col; c = c + 1) begin
            checks = checks + 1;
            if (out_gold[o][c] != file_out[o][c]) begin
                file_mismatch = file_mismatch + 1;
                if (file_mismatch <= 8)
                    $display("FILE MISMATCH o %0d col %0d: out.txt %0d, golden conv %0d",
                             o, c, file_out[o][c], out_gold[o][c]);
            end
        end
    if (file_mismatch == 0)
        $display("Files loaded: out.txt == ReLU(conv(activation.txt, weight.txt)) for all %0d values",
                 len_onij*col);
    else begin
        errors = errors + file_mismatch;
        $display("ERROR: %0d out.txt values disagree with the golden conv", file_mismatch);
    end
end
endtask

// ---------------------------------------------------------------- data movers
task xmem_to_l0(input [10:0] base, input integer len);
begin
    for (t = 0; t < len + 1; t = t + 1) begin
        tick;
        if (t < len) begin CEN_xmem = 0; WEN_xmem = 1; A_xmem = base + t; end
        else         begin CEN_xmem = 1; WEN_xmem = 1; end
        l0_wr = (t > 0);
    end
    tick; l0_wr = 0; A_xmem = 0;
end
endtask

// activations of nt tiles -> XMEM[act_base + tile*36 + nij]
task write_acts(input integer nt, input integer m2);
begin
    for (tile = 0; tile < nt; tile = tile + 1)
        for (n = 0; n < len_nij; n = n + 1) begin
            tick; D_xmem = act_word(n, tile, m2); WEN_xmem = 0; CEN_xmem = 0; A_xmem = act_base + tile*len_nij + n;
        end
    tick; WEN_xmem = 1; CEN_xmem = 1; A_xmem = 0;
end
endtask

// weights of kernel offset k -> XMEM -> L0 -> array (WS load)
task load_weights(input integer k, input integer tl, input integer m2);
    integer nw;
begin
    nw = m2 ? 2*col : col;
    for (t = 0; t < nw; t = t + 1) begin
        tick; D_xmem = wgt_word(k, t, tl, m2); WEN_xmem = 0; CEN_xmem = 0; A_xmem = W_BASE + t;
    end
    tick; WEN_xmem = 1; CEN_xmem = 1; A_xmem = 0;
    xmem_to_l0(W_BASE, nw);
    tick; l0_rd = 1; load = 1;
    repeat ((m2 ? 3*col : 2*col) - 1) tick;     // last PE captures its weight(s)
    load = 0; l0_rd = 0;
    repeat (row + col + 4) tick;
end
endtask

// stream len activation words from XMEM[base] through the array
task execute_pixels(input [10:0] base, input integer len);
begin
    xmem_to_l0(base, len);
    tick; l0_rd = 1; execute = 1;
    repeat (len) tick;
    l0_rd = 0; execute = 0;
    repeat (row + col + 4) tick;
end
endtask

task ofifo_to_pmem(input [10:0] base, input integer len);
begin
    for (t = 0; t < len + 1; t = t + 1) begin
        tick;
        ofifo_rd = (t < len);
        if (t > 0) begin CEN_pmem = 0; WEN_pmem = 0; A_pmem = base + t - 1; end
    end
    tick; CEN_pmem = 1; WEN_pmem = 1; A_pmem = 0; ofifo_rd = 0;
end
endtask

// ---------------------------------------------------------------- PMEM write monitor + traffic counters
integer mc;
reg signed [psum_bw-1:0] m_got, m_exp;
always @(posedge clk) begin
    if (CEN_xmem_q == 1'b0 && WEN_xmem_q == 1'b1)
        xmem_reads = xmem_reads + 1;
    if (!reset && core_instance.corelet_instance.mac_valid[0] === 1'b1)
        ofifo_wrs = ofifo_wrs + 1;
    if (!reset && CEN_pmem_q == 1'b0 && WEN_pmem_q == 1'b1)
        pmem_reads = pmem_reads + 1;
    if (!reset && CEN_pmem_q == 1'b0 && WEN_pmem_q == 1'b0) begin
        pmem_writes = pmem_writes + 1;
        for (mc = 0; mc < col; mc = mc + 1) begin
            m_got = core_instance.pmem_in[mc*psum_bw +: psum_bw];
            if (pm_final) m_exp = raw_gold[A_pmem_q][mc];
            else          m_exp = psum_run[A_pmem_q / (len_kij*len_nij)]
                                          [(A_pmem_q % (len_kij*len_nij)) / len_nij]
                                          [A_pmem_q % len_nij][mc];
            checks = checks + 1;
            if (m_got !== m_exp) begin
                errors = errors + 1;
                $display("[%0t] PMEM write ERROR addr %0d col %0d: got %0d expected %0d",
                         $time, A_pmem_q, mc, m_got, m_exp);
            end
        end
    end
end

// ---------------------------------------------------------------- SFU output check
task check_sfp(input integer oo);
begin
    bad = 0;
    for (c = 0; c < col; c = c + 1) begin
        got  = sfp_out[c*psum_bw +: psum_bw];
        res_out[run_id][oo][c] = got;
        res_raw[run_id][oo][c] = sfp_raw[c];
        checks = checks + 2;
        expv = out_gold[oo][c];
        if (got !== expv) begin
            bad = 1; errors = errors + 1;
            $display("   o %0d col %0d: sfp_out %0d expected %0d", oo, c, got, expv);
        end
        expv = raw_gold[oo][c];
        if (sfp_raw[c] !== expv) begin
            bad = 1; errors = errors + 1;
            $display("   o %0d col %0d: SFU accumulator %0d expected %0d (pre-ReLU)", oo, c, sfp_raw[c], expv);
        end

    end
    if (bad) $display("%2d-th output featuremap ERROR", oo);
end
endtask

// baseline SFU pass: per output pixel, add its nt*9 PMEM psums, then check
task sfu_accumulate(input integer nt);
begin
    for (o = 0; o < len_onij; o = o + 1) begin
        tick; reset = 1;
        tick; reset = 0;
        for (j = 0; j < nt*len_kij + 1; j = j + 1) begin
            tick;
            if (j < nt*len_kij) begin
                CEN_pmem = 0; WEN_pmem = 1;
                A_pmem = j*len_nij + nij_of(o, j % len_kij);   // j = tile*9 + kij
            end else begin CEN_pmem = 1; WEN_pmem = 1; end
            acc = (j > 0);
        end
        tick; acc = 0;
        repeat (2) tick;
        check_sfp(o);
    end
end
endtask

// ---------------------------------------------------------------- run framing
task begin_run(input integer id, input [8*28-1:0] nm);
begin
    run_id = id; ran[id] = 1; run_nm[id] = nm;
    err_base = errors; t0 = cyc;
    pmem_writes = 0; pmem_reads = 0; xmem_reads = 0; ofifo_wrs = 0;

end
endtask

task end_run;
begin
    run_cyc[run_id] = cyc - t0;
    run_xr[run_id]  = xmem_reads;
    run_ow[run_id]  = ofifo_wrs;
    run_pw[run_id]  = pmem_writes;
    run_pr[run_id]  = pmem_reads;

    run_err[run_id] = errors - err_base;
    $display("%0s: %0s, %0d cycles", run_nm[run_id], run_err[run_id] ? "FAIL" : "PASS", run_cyc[run_id]);
end
endtask

// exact traffic counts of the current run
task expect_counts(input integer e_xr, input integer e_ow, input integer e_pw, input integer e_pr);
begin
    checks = checks + 1;
    if (xmem_reads != e_xr || ofifo_wrs != e_ow || pmem_writes != e_pw || pmem_reads != e_pr) begin
        errors = errors + 1;
        $display("COUNT ERROR %0s: XMEM reads %0d / OFIFO writes %0d / PMEM writes %0d / PMEM reads %0d, expected %0d / %0d / %0d / %0d",
                 run_nm[run_id], xmem_reads, ofifo_wrs, pmem_writes, pmem_reads, e_xr, e_ow, e_pw, e_pr);
    end
end
endtask

// baseline WS flow (the vanilla schedule): nt input-channel tiles, m2 = 2-bit mode
task run_ws_base(input integer id, input [8*28-1:0] nm, input integer nt, input integer m2);
begin
    pm_final = 0; act_base = 0;
    do_reset;
    begin_run(id, nm);
    write_acts(nt, m2);
    for (tile = 0; tile < nt; tile = tile + 1)
        for (kij = 0; kij < len_kij; kij = kij + 1) begin
            do_reset;
            load_weights(kij, tile, m2);

            execute_pixels(act_base + tile*len_nij, len_nij);
            checks = checks + 1;
            if (ofifo_valid !== 1'b1) begin
                errors = errors + 1;
                $display("[%0t] ERROR kij %0d: ofifo_valid low after execution", $time, kij);
            end
            ofifo_to_pmem((tile*len_kij + kij)*len_nij, len_nij);
            repeat (3) tick;
            checks = checks + 1;
            if (ofifo_valid !== 1'b0) begin
                errors = errors + 1;
                $display("[%0t] ERROR kij %0d: ofifo_valid still high after drain", $time, kij);
            end
        end

    sfu_accumulate(nt);
    expect_counts(nt*len_kij*((m2 ? 2*col : col) + len_nij) , nt*len_kij*len_nij,
                  nt*len_kij*len_nij, nt*len_kij*len_onij);
    end_run;
end
endtask

// all runs of one layer must give the same outputs (pre-ReLU and ReLU)
task compare_runs(input integer x, input integer ref_id);
    integer raw_d, out_d;
begin
    raw_d = 0; out_d = 0;
    for (o = 0; o < len_onij; o = o + 1)
        for (c = 0; c < col; c = c + 1) begin
            if (res_raw[x][o][c] != res_raw[ref_id][o][c]) raw_d = raw_d + 1;
            if (res_out[x][o][c] != res_out[ref_id][o][c]) out_d = out_d + 1;
        end
    checks = checks + 1;
    errors = errors + raw_d + out_d;
    $display("%-28s vs %-28s: mismatches pre-ReLU %0d, ReLU %0d (of %0d)",
             run_nm[x], run_nm[ref_id], raw_d, out_d, len_onij*col);
end
endtask

task print_runs;
begin
    $display("run                           result   cycles   XMEM reads   OFIFO writes   PMEM writes   PMEM reads");
    for (a = 0; a < NRUN; a = a + 1)
        if (ran[a])
            $display("%-28s  %-6s  %7d  %11d  %13d  %12d  %11d", run_nm[a], run_err[a] ? "FAIL" : "PASS",
                     run_cyc[a], run_xr[a], run_ow[a], run_pw[a], run_pr[a]);
end
endtask

function real pct(input integer num, input integer den);
    pct = (den == 0) ? 0.0 : 100.0 * num / den;
endfunction

// ---------------------------------------------------------------- Alpha 2 golden: running sums
integer part_gold [0:len_kij-1][0:len_onij-1][0:col-1];        // sum over kij' <= kij
task compute_part_gold;
begin
    for (o = 0; o < len_onij; o = o + 1)
        for (c = 0; c < col; c = c + 1) begin
            s = 0;
            for (kij = 0; kij < len_kij; kij = kij + 1) begin
                s = s + psum_run[0][kij][nij_of(o, kij)][c];
                part_gold[kij][o][c] = s;
            end
        end
end
endtask

// ---------------------------------------------------------------- Alpha 2 window read
// 16 reads with win_rd (inst[44]) set and A_xmem held at the activation base;
// xmem_agen in core.v supplies base + nij_of(o, kij), o = 0..15
integer agen_base;
task xmem_to_l0_win;
begin
    agen_base = act_base;
    for (t = 0; t < len_onij + 1; t = t + 1) begin
        tick;
        if (t < len_onij) begin CEN_xmem = 0; WEN_xmem = 1; A_xmem = act_base; win_rd = 1; end
        else              begin CEN_xmem = 1; WEN_xmem = 1; win_rd = 0; end
        l0_wr = (t > 0);
    end
    tick; l0_wr = 0; A_xmem = 0;
end
endtask

// address generator monitor: every windowed read must hit base + nij_of(k, kij)
integer agen_k = 0, agen_rds = 0, e_addr;
always @(posedge clk) begin
    if (reset)
        agen_k = 0;
    else if (win_rd_q && !CEN_xmem_q && WEN_xmem_q) begin
        e_addr = agen_base + nij_of(agen_k % len_onij, kij_q);
        checks = checks + 1;
        if (core_instance.xmem_addr !== e_addr[10:0]) begin
            errors = errors + 1;
            $display("[%0t] AGEN ERROR kij %0d read %0d: XMEM address %0d expected %0d",
                     $time, kij_q, agen_k, core_instance.xmem_addr, e_addr);
        end
        agen_k   = agen_k + 1;
        agen_rds = agen_rds + 1;
    end
end

// ---------------------------------------------------------------- Alpha 2 pop monitor
integer a2_pops, a2_kij, e_nij, e_o;
reg     a2_mon = 0;
reg signed [psum_bw-1:0] pm_got, pm_exp;
always @(posedge clk) begin
    if (a2_mon && !reset && core_instance.corelet_instance.acc_pop) begin
        // pop number = output pixel o; its input pixel is nij_of(o, kij)
        e_o    = a2_pops;
        e_nij  = nij_of(e_o, a2_kij);
        checks = checks + 1;
        if (core_instance.corelet_instance.acc_o_idx !== e_o[3:0]) begin
            errors = errors + 1;
            $display("[%0t] A2 MAP ERROR kij %0d pop %0d: o_idx %0d", $time, a2_kij, a2_pops,
                     core_instance.corelet_instance.acc_o_idx);
        end
        for (mc = 0; mc < col; mc = mc + 1) begin
            pm_got = core_instance.corelet_instance.ofifo_out[mc*psum_bw +: psum_bw];
            pm_exp = psum_run[0][a2_kij][e_nij][mc];
            checks = checks + 1;
            if (pm_got !== pm_exp) begin
                errors = errors + 1;
                $display("[%0t] A2 POP ERROR kij %0d o %0d (nij %0d) col %0d: got %0d expected %0d",
                         $time, a2_kij, a2_pops, e_nij, mc, pm_got, pm_exp);
            end
        end
        a2_pops = a2_pops + 1;
    end
end

// read one finished output from PMEM through the SFU and check it
task sfu_check_one(input [10:0] addr, input integer oo);
begin
    tick; reset = 1;
    tick; reset = 0;
    tick; CEN_pmem = 0; WEN_pmem = 1; A_pmem = addr;
    tick; CEN_pmem = 1; acc = 1;
    tick; acc = 0;
    repeat (2) tick;
    check_sfp(oo);
end
endtask

// ---------------------------------------------------------------- Alpha 2 run
task run_a2(input integer id, input [8*28-1:0] nm);
begin
    otf = 1; pm_final = 1; act_base = A2_BASE;
    do_reset;
    begin_run(id, nm);
    agen_rds = 0;
    write_acts(1, 0);
    for (kij = 0; kij < len_kij; kij = kij + 1) begin
        kij_i = kij; a2_kij = kij; a2_pops = 0;
        do_reset;
        load_weights(kij, 0, 0);
        a2_mon = 1;
        xmem_to_l0_win;                              // only the 16 window pixels
        tick; l0_rd = 1; execute = 1;
        repeat (len_onij) tick;
        l0_rd = 0; execute = 0;
        repeat (row + col + 4) tick;
        a2_mon = 0;
        checks = checks + 1;
        if (ofifo_valid !== 1'b0 || a2_pops != len_onij) begin
            errors = errors + 1;
            $display("[%0t] A2 ERROR kij %0d: %0d pops (expected %0d), ofifo_valid %b",
                     $time, kij, a2_pops, len_onij, ofifo_valid);
        end
        for (o = 0; o < len_onij; o = o + 1)
            for (c = 0; c < col; c = c + 1) begin
                got = core_instance.corelet_instance.psum_acc_instance.buf_q[o][c*psum_bw +: psum_bw];
                checks = checks + 1;
                if (got !== part_gold[kij][o][c]) begin
                    errors = errors + 1;
                    $display("[%0t] A2 BUF ERROR kij %0d o %0d col %0d: got %0d expected %0d",
                             $time, kij, o, c, got, part_gold[kij][o][c]);
                end
            end
    end
    checks = checks + 1;
    if (pmem_writes != 0) begin
        errors = errors + 1;
        $display("A2 ERROR: %0d PMEM writes during compute", pmem_writes);
    end
    // write-back: PMEM[o] <- psum_acc[o] (acc_wb, psum_acc read address = A_pmem[3:0])
    for (o = 0; o < len_onij; o = o + 1) begin
        tick; CEN_pmem = 0; WEN_pmem = 0; A_pmem = o; acc_wb = 1;
    end
    tick; CEN_pmem = 1; WEN_pmem = 1; A_pmem = 0; acc_wb = 0;
    tick;
    for (o = 0; o < len_onij; o = o + 1)
        sfu_check_one(o, o);
    otf = 0;
    expect_counts(len_kij*(col + len_onij), len_kij*len_onij, len_onij, len_onij);
    checks = checks + 1;
    if (agen_rds != len_kij*len_onij) begin
        errors = errors + 1;
        $display("A2 ERROR: %0d generated XMEM addresses, expected %0d", agen_rds, len_kij*len_onij);
    end
    end_run;
end
endtask

// ---------------------------------------------------------------- main
initial begin
    errors = 0; checks = 0;
    for (a = 0; a < NRUN; a = a + 1) ran[a] = 0;
    get_seed;
`ifdef DUMP
    $dumpfile("alpha2_tb.vcd");
    $dumpvars(0, alpha2_tb);
`endif
    load_files;
    compute_golden(1);
    check_out_file;
    compute_part_gold;

    $display("############ run 0: files, WS baseline (alpha 2 off) ############");
    run_ws_base(0, "files WS baseline", 1, 0);
    $display("############ run 1: files, WS alpha 2 (windowed, on-the-fly) ############");
    run_a2(1, "files WS alpha 2");

    gen_rand4;
    compute_golden(1);
    compute_part_gold;
    $display("random layer rand-4b generated (seed %0d)", seed0);
    $display("############ run 2: rand-4b, WS baseline (alpha 2 off) ############");
    run_ws_base(2, "rand WS baseline", 1, 0);
    $display("############ run 3: rand-4b, WS alpha 2 (windowed, on-the-fly) ############");
    run_a2(3, "rand WS alpha 2");

    $display("##################################################");
    compare_runs(1, 0);
    compare_runs(3, 2);
    print_runs;
    $display("alpha 2 vs baseline: cycles %0d -> %0d (%0.1f%%), PMEM accesses %0d -> %0d, XMEM reads %0d -> %0d, OFIFO writes %0d -> %0d",
             run_cyc[0], run_cyc[1], pct(run_cyc[1] - run_cyc[0], run_cyc[0]),
             run_pw[0] + run_pr[0], run_pw[1] + run_pr[1], run_xr[0], run_xr[1], run_ow[0], run_ow[1]);

    $display("==================================================");
    if (errors == 0) begin
        $display("############ No error detected ##############");
        $display("alpha2_tb PASSED  (%0d checks, seed %0d)", checks, seed0);
    end else
        $display("alpha2_tb FAILED  (%0d errors / %0d checks)", errors, checks);
    $display("==================================================");
    repeat (10) tick;
    $finish;
end

initial begin
    #20_000_000;
    $display("alpha2_tb TIMEOUT");
    $finish;
end

endmodule
