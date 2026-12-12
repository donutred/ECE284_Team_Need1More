// alpha4_tb.v -- self-checking testbench for Alpha 4 only: zero-activation and
//                zero-weight gating in the PE (mac_tile.v), WS
//
// Stimulus
//   files    activation.txt / weight.txt / out.txt in hardware/sim (VGG16 features[27]).
//   rand-4b  seeded random layer (+SEED=<n>, default 284): 8 channels, zero border,
//            about half the activations 0, weights -8..7 with about a quarter 0 -- many
//            more zero weights than the model layer, so weight-only skips are frequent.
//
// Runs (on each layer)
//   0 / 2  WS baseline, gating off (zg_en = 0)
//   1 / 3  WS baseline, gating on  (zg_en = 1)
//
// Checks
//   * golden model (TB conv) == out.txt before any hardware check
//   * every PMEM write == golden per-kij psum, SFU outputs == golden, in both runs
//   * ZG ERROR  a gated MAC (zero activation) outputs out_e = 0 and holds a_q
//   * ZW ERROR  a weight-only skip replaces a product that really is 0, and out_s == c_q
//   * exact MAC operations, activation-gated MACs and skipped MACs per run, predicted from
//     the zero pattern of the layer (0 gated / skipped with zg_en = 0)
//   * gating on vs off: same cycles and PMEM traffic, exactly `gated` fewer a_q loads,
//     identical outputs
`timescale 1ns/1ps

module alpha4_tb;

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
reg zg_q = 0;                           // Alpha 4
reg zg = 0;

wire ofifo_valid;
wire [col*psum_bw-1:0] sfp_out;

assign inst_q[44:42] = 3'b000;         // other alphas
assign inst_q[41]    = zg_q;           // Alpha 4: zero gating enable
assign inst_q[40:34] = 7'd0;           // other alphas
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
    zg_q       <= zg;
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
    mac_ops = 0; mac_gated = 0; mac_skip = 0; mac_wskip = 0; a_loads = 0; tg_a = 0; tg_p = 0;
    mon_on = 1;
end
endtask

task end_run;
begin
    run_cyc[run_id] = cyc - t0;
    run_xr[run_id]  = xmem_reads;
    run_ow[run_id]  = ofifo_wrs;
    run_pw[run_id]  = pmem_writes;
    run_pr[run_id]  = pmem_reads;
    mon_on = 0;
    check_gating_counts;
    st_ops[run_id] = mac_ops; st_g[run_id] = mac_gated; st_sk[run_id] = mac_skip;
    st_ws[run_id] = mac_wskip; st_al[run_id] = a_loads; st_ta[run_id] = tg_a; st_tp[run_id] = tg_p;
    $display("%0s: %0d MAC ops, %0d activation-gated, %0d skipped (%0d zero-weight only)",
             run_nm[run_id], mac_ops, mac_gated, mac_skip, mac_wskip);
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

// ---------------------------------------------------------------- Alpha 4 expected counts
// MACs skipped by zero gating in the WS schedule (zero activation OR zero weight)
function integer ws_skips(input integer dummy);
    integer kk, nn, rr, cc;
    reg [row*bw-1:0] aw;
    begin
        ws_skips = 0;
        for (kk = 0; kk < len_kij; kk = kk + 1)
            for (nn = 0; nn < len_nij; nn = nn + 1) begin
                aw = act_word(nn, 0, 0);
                for (rr = 0; rr < row; rr = rr + 1)
                    for (cc = 0; cc < col; cc = cc + 1)
                        if (aw[rr*bw +: bw] == 0 || W[kk][cc][rr] == 0) ws_skips = ws_skips + 1;
            end
    end
endfunction

// zero activation lanes over the 36 input pixels (each one gates 8 PEs per kij)
function integer zero_lanes(input integer dummy);
    integer nn, rr;
    reg [row*bw-1:0] w;
    begin
        zero_lanes = 0;
        for (nn = 0; nn < len_nij; nn = nn + 1) begin
            w = act_word(nn, 0, 0);
            for (rr = 0; rr < row; rr = rr + 1)
                if (w[rr*bw +: bw] == 0) zero_lanes = zero_lanes + 1;
        end
    end
endfunction

function integer zero_wgts(input integer dummy);
    integer kk, cc, ii;
    begin
        zero_wgts = 0;
        for (kk = 0; kk < len_kij; kk = kk + 1)
            for (cc = 0; cc < col; cc = cc + 1)
                for (ii = 0; ii < row; ii = ii + 1)
                    if (W[kk][cc][ii] == 0) zero_wgts = zero_wgts + 1;
    end
endfunction

function integer popc(input [15:0] v);
    integer k;
    begin
        popc = 0;
        for (k = 0; k < 16; k = k + 1) popc = popc + (v[k] === 1'b1);
    end
endfunction

// ---------------------------------------------------------------- per-PE monitor
integer mac_ops, mac_gated, mac_skip, mac_wskip, a_loads, tg_a, tg_p;
integer st_ops [0:NRUN-1], st_g [0:NRUN-1], st_sk [0:NRUN-1], st_ws [0:NRUN-1];
integer st_al  [0:NRUN-1], st_ta [0:NRUN-1], st_tp [0:NRUN-1];
reg     mon_on = 0;

genvar gr, gc;
generate
for (gr = 1; gr <= row; gr = gr + 1) begin : mon_r
    for (gc = 1; gc <= col; gc = gc + 1) begin : mon_c
        wire [bw-1:0]      aq  = core_instance.corelet_instance.mac_array_instance.row_num[gr].mac_row_instance.col_num[gc].mac_tile_instance.a_q;
        wire [bw-1:0]      oe  = core_instance.corelet_instance.mac_array_instance.row_num[gr].mac_row_instance.col_num[gc].mac_tile_instance.out_e;
        wire [2*bw:0]      pr  = core_instance.corelet_instance.mac_array_instance.row_num[gr].mac_row_instance.col_num[gc].mac_tile_instance.mac_instance.product;
        wire [psum_bw-1:0] cq  = core_instance.corelet_instance.mac_array_instance.row_num[gr].mac_row_instance.col_num[gc].mac_tile_instance.c_q;
        wire [1:0]         iq  = core_instance.corelet_instance.mac_array_instance.row_num[gr].mac_row_instance.col_num[gc].mac_tile_instance.inst_q;
        wire               zq  = core_instance.corelet_instance.mac_array_instance.row_num[gr].mac_row_instance.col_num[gc].mac_tile_instance.zero_q;
        wire               al  = core_instance.corelet_instance.mac_array_instance.row_num[gr].mac_row_instance.col_num[gc].mac_tile_instance.a_load;
        wire               sk  = core_instance.corelet_instance.mac_array_instance.row_num[gr].mac_row_instance.col_num[gc].mac_tile_instance.skip;
        wire [psum_bw-1:0] osv = core_instance.corelet_instance.mac_array_instance.row_num[gr].mac_row_instance.col_num[gc].mac_tile_instance.out_s;
        reg [bw-1:0]      a_prev = 0;
        reg [2*bw:0]      p_prev = 0;
        reg               pv = 0;

        always @(posedge clk) begin
            if (reset)
                pv = 0;
            else if (mon_on) begin
                if (pv) begin
                    tg_a = tg_a + popc(aq ^ a_prev);
                    tg_p = tg_p + popc(pr ^ p_prev);
                end
                if (al) a_loads = a_loads + 1;
                if (iq[1]) begin
                    mac_ops = mac_ops + 1;
                    if (sk) begin
                        mac_skip = mac_skip + 1;
                        if (!zq) begin
                            // weight-only skip: the product it replaces must really be 0
                            mac_wskip = mac_wskip + 1;
                            checks = checks + 1;
                            if (pr !== 0 || osv !== cq) begin
                                errors = errors + 1;
                                $display("[%0t] ZW ERROR PE(%0d,%0d): weight skip with product %0d, out_s %0d, c_q %0d",
                                         $time, gr-1, gc-1, pr, osv, cq);
                            end
                        end
                    end
                    if (zq) begin
                        mac_gated = mac_gated + 1;
                        checks = checks + 1;
                        if (oe !== {bw{1'b0}} || (pv && aq !== a_prev)) begin
                            errors = errors + 1;
                            $display("[%0t] ZG ERROR PE(%0d,%0d): gated MAC with out_e %0d, a_q %0d -> %0d",
                                     $time, gr-1, gc-1, oe, a_prev, aq);
                        end
                    end
                end
                pv = 1;
            end
            a_prev = aq; p_prev = pr;
        end
    end
end
endgenerate

integer e_ops, e_g, e_sk;
task check_gating_counts;
begin
    e_ops = len_kij*len_nij*row*col;
    e_g   = zg ? len_kij*col*zero_lanes(0) : 0;
    e_sk  = zg ? ws_skips(0) : 0;
    checks = checks + 1;
    if (mac_ops != e_ops || mac_gated != e_g || mac_skip != e_sk) begin
        errors = errors + 1;
        $display("ZG ERROR %0s: %0d MAC ops / %0d gated / %0d skipped, expected %0d / %0d / %0d",
                 run_nm[run_id], mac_ops, mac_gated, mac_skip, e_ops, e_g, e_sk);
    end
end
endtask

// gating on vs off: same timing and traffic, only the a_q loads drop
task zg_pair(input integer off, input integer on);
begin
    checks = checks + 2;
    if (run_cyc[off] != run_cyc[on] || run_pw[off] != run_pw[on] || run_pr[off] != run_pr[on]) begin
        errors = errors + 1;
        $display("ZG ERROR: gating changed cycles or PMEM traffic");
    end
    if (st_al[on] != st_al[off] - st_g[on]) begin
        errors = errors + 1;
        $display("ZG ERROR: a_q loads %0d -> %0d, expected %0d fewer", st_al[off], st_al[on], st_g[on]);
    end
    $display("zero gating on the layer: %0d of %0d activation lanes are 0, %0d of %0d weights are 0",
             zero_lanes(0), len_nij*row, zero_wgts(0), len_kij*col*row);
    $display("  activation-gated MACs : %0d / %0d (%0.1f%%)", st_g[on], st_ops[on], pct(st_g[on], st_ops[on]));
    $display("  skipped MACs          : %0d / %0d (%0.1f%%), of which %0d zero-weight only",
             st_sk[on], st_ops[on], pct(st_sk[on], st_ops[on]), st_ws[on]);
    $display("  a_q register loads    : %0d -> %0d (%0.1f%%)", st_al[off], st_al[on], pct(st_al[on] - st_al[off], st_al[off]));
    $display("  a_q bit toggles       : %0d -> %0d (%0.1f%%)", st_ta[off], st_ta[on], pct(st_ta[on] - st_ta[off], st_ta[off]));
    $display("  multiplier toggles    : %0d -> %0d (%0.1f%%)", st_tp[off], st_tp[on], pct(st_tp[on] - st_tp[off], st_tp[off]));
end
endtask

// ---------------------------------------------------------------- main
initial begin
    errors = 0; checks = 0;
    for (a = 0; a < NRUN; a = a + 1) ran[a] = 0;
    get_seed;
`ifdef DUMP
    $dumpfile("alpha4_tb.vcd");
    $dumpvars(0, alpha4_tb);
`endif
    load_files;
    compute_golden(1);
    check_out_file;

    $display("############ run 0: files, WS gating off ############");
    zg = 0;
    run_ws_base(0, "files WS gating off", 1, 0);
    $display("############ run 1: files, WS gating on ############");
    zg = 1;
    run_ws_base(1, "files WS gating on", 1, 0);
    zg = 0;
    compare_runs(1, 0);
    $display("---------------- files layer ----------------");
    zg_pair(0, 1);

    gen_rand4;
    compute_golden(1);
    $display("random layer rand-4b generated (seed %0d)", seed0);
    $display("############ run 2: rand-4b, WS gating off ############");
    zg = 0;
    run_ws_base(2, "rand WS gating off", 1, 0);
    $display("############ run 3: rand-4b, WS gating on ############");
    zg = 1;
    run_ws_base(3, "rand WS gating on", 1, 0);
    zg = 0;
    compare_runs(3, 2);
    $display("---------------- rand-4b layer ----------------");
    zg_pair(2, 3);

    $display("##################################################");
    print_runs;

    $display("==================================================");
    if (errors == 0) begin
        $display("############ No error detected ##############");
        $display("alpha4_tb PASSED  (%0d checks, seed %0d)", checks, seed0);
    end else
        $display("alpha4_tb FAILED  (%0d errors / %0d checks)", errors, checks);
    $display("==================================================");
    repeat (10) tick;
    $finish;
end

initial begin
    #20_000_000;
    $display("alpha4_tb TIMEOUT");
    $finish;
end

endmodule
