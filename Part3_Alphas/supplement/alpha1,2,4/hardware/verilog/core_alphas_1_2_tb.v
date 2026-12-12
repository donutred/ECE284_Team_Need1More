// core_alphas_1_2_tb.v -- file-driven, self-checking testbench for
//                           verilog/core_alphas_1_2_zero_gating/core.v
//   Alpha 1        : WS/OS reconfigurable array          (inst[34] mode)
//   Alpha 2        : on-the-fly PSUM accumulation         (inst[40:35])
//   Minor alpha 2  : zero-activation gating in every PE   (inst[41] zg_en)
//
// Instruction bus [41:0]
//   [41]    zg_en   zero-activation gating                     (minor alpha 2)
//   [40:37] kij     kernel offset of the current WS pass        (alpha 2)
//   [36]    acc_wb  PMEM D <- psum_acc[A_pmem[3:0]]              (alpha 2)
//   [35]    otf_en  auto-drain OFIFO into psum_acc (WS only)     (alpha 2)
//   [34]    mode    0 = WS, 1 = OS                               (alpha 1)
//   [33:0]  unchanged from the baseline core
//
// Reads activation.txt / weight.txt / out.txt (default ../software/*.txt,
// override with +ACT= +WGT= +OUT=) and runs the same layer three ways, each
// with gating off and on (6 runs):
//
//   WS base    (otf_en = 0): OFIFO -> PMEM, 324 psum writes, 144 SFU reads
//   WS alpha2  (otf_en = 1): psum_acc accumulates on the fly, 16 writes/reads
//   OS         (mode = 1)  : output stationary, 16 writes/reads
//
// Plusargs  +MODE=base | a2 | os | all   (default all)
//           +ZG=off | on | both          (default both)
//
// Checks
//   all     : out.txt == ReLU(conv(activation.txt, weight.txt))
//             sfp_out == out.txt for every output pixel
//             every PMEM write against its golden value
//   base    : ofifo_valid after execute / after drain, 324 PMEM writes
//   a2      : every OFIFO pop (row, keep, o_idx), per-kij accumulator contents,
//             0 psum writes, 16 output writes, 16 PMEM reads
//   gating  : per PE, every cycle: a gated MAC (zero_q) sends out_e = 0 and
//             holds a_q; total MAC ops and gated MACs equal the counts
//             predicted from the activation data; gating off -> 0 gated;
//             gating on/off give identical cycles and PMEM traffic
//   compare : all runs give identical pre-ReLU sums and outputs
// Reports   : cycles + PMEM traffic (alpha 1, alpha 2) and MAC-array activity
//             (MAC ops, gated MACs, a_q loads, a_q / product / c_q toggles,
//             OS c_q writes) with and without gating (minor alpha 2)
`timescale 1ns/1ps

module core_alphas_1_2_tb;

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
parameter W_BASE   = 11'd1024;
parameter OS_LEN   = row * len_kij;
parameter OS_PRE   = 54;
parameter OS_REF   = OS_LEN - OS_PRE;

reg clk   = 0;
reg reset = 1;

wire [41:0] inst_q;

reg [bw*row-1:0] D_xmem_q = 0;
reg CEN_xmem = 1, WEN_xmem = 1;  reg [10:0] A_xmem = 0;
reg CEN_xmem_q = 1, WEN_xmem_q = 1;  reg [10:0] A_xmem_q = 0;
reg CEN_pmem = 1, WEN_pmem = 1;  reg [10:0] A_pmem = 0;
reg CEN_pmem_q = 1, WEN_pmem_q = 1;  reg [10:0] A_pmem_q = 0;
reg ofifo_rd_q = 0, ififo_wr_q = 0, ififo_rd_q = 0;
reg l0_rd_q = 0, l0_wr_q = 0, execute_q = 0, load_q = 0, acc_q = 0, mode_q = 0;
reg otf_q = 0, acc_wb_q = 0;  reg [3:0] kij_q = 0;  reg zg_q = 0;

reg [bw*row-1:0] D_xmem = 0;
reg ofifo_rd = 0, ififo_wr = 0, ififo_rd = 0;
reg l0_rd = 0, l0_wr = 0, execute = 0, load = 0, acc = 0, mode = 0;
reg otf = 0, acc_wb = 0;  reg [3:0] kij_i = 0;  reg zg = 0;

wire ofifo_valid;
wire [col*psum_bw-1:0] sfp_out;

assign inst_q[41]    = zg_q;
assign inst_q[40:37] = kij_q;
assign inst_q[36]    = acc_wb_q;
assign inst_q[35]    = otf_q;
assign inst_q[34]    = mode_q;
assign inst_q[33]    = acc_q;
assign inst_q[32]    = CEN_pmem_q;
assign inst_q[31]    = WEN_pmem_q;
assign inst_q[30:20] = A_pmem_q;
assign inst_q[19]    = CEN_xmem_q;
assign inst_q[18]    = WEN_xmem_q;
assign inst_q[17:7]  = A_xmem_q;
assign inst_q[6]     = ofifo_rd_q;
assign inst_q[5]     = ififo_wr_q;
assign inst_q[4]     = ififo_rd_q;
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
    ififo_wr_q <= ififo_wr;
    ififo_rd_q <= ififo_rd;
    l0_rd_q    <= l0_rd;
    l0_wr_q    <= l0_wr;
    execute_q  <= execute;
    load_q     <= load;
    acc_q      <= acc;
    mode_q     <= mode;
    otf_q      <= otf;
    acc_wb_q   <= acc_wb;
    kij_q      <= kij_i;
    zg_q       <= zg;
end

always #5 clk = ~clk;

// ---------------------------------------------------------------- data/golden
reg        [bw*row-1:0]      act_word [0:len_nij-1];
reg        [bw*row-1:0]      wgt_word [0:len_kij*col-1];
reg        [col*psum_bw-1:0] out_word [0:len_onij-1];
reg        [bw-1:0] X [0:len_nij-1][0:row-1];                 // X[nij][ic]
reg signed [bw-1:0] W [0:len_kij-1][0:col-1][0:row-1];        // W[kij][oc][ic]
integer psum_gold [0:len_kij-1][0:len_nij-1][0:col-1];
integer part_gold [0:len_kij-1][0:len_onij-1][0:col-1];       // sum over kij' <= kij
integer raw_gold  [0:len_onij-1][0:col-1];
integer out_gold  [0:len_onij-1][0:col-1];

reg [col*bw-1:0] os_wgt [0:OS_LEN-1];
reg [row*bw-1:0] os_act [0:1][0:OS_LEN-1];

// results per run: 0 = WS base, 1 = WS alpha 2, 2 = OS; +3 with gating on
integer res_raw [0:5][0:len_onij-1][0:col-1];
integer res_out [0:5][0:len_onij-1][0:col-1];
integer run_cyc [0:5], run_err [0:5], run_pw [0:5], run_pr [0:5];
reg     ran     [0:5];
// MAC-array activity per run (minor alpha 2)
integer st_ops [0:5], st_g [0:5], st_al [0:5], st_ta [0:5], st_tp [0:5], st_cl [0:5], st_tc [0:5];
integer zX, zOS;            // zero activations in the WS stream / OS stream
reg [8*16-1:0] zg_arg;
integer zi;

integer errors, checks, file_mismatch, cyc, t0, err_base, run_id;
integer pmem_writes, pmem_reads, e_ops, e_g;
integer t, i, j, n, r, c, kij, ic, o, p, s, xv, wv, a, b;
reg signed [psum_bw-1:0] got, expv;
reg [8*256-1:0] act_file, wgt_file, out_file;
reg [8*16-1:0] mode_arg;
reg pm_final = 0;   // PMEM monitor golden: 0 = per-kij psum, 1 = final pre-ReLU output

wire signed [psum_bw-1:0] sfp_raw [0:col-1];
genvar g;
generate
    for (g = 0; g < col; g = g + 1) begin : tap
        assign sfp_raw[g] = core_instance.corelet_instance.sfp_instance.sfp_lane[g].psum_q;
    end
endgenerate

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

function integer nij_of(input integer o_idx, input integer kij_idx);
    nij_of = ((o_idx / no_dim) + (kij_idx / k_dim)) * ni_dim
           +  (o_idx % no_dim) + (kij_idx % k_dim);
endfunction

// ---------------------------------------------------------------- file reader
reg [127:0] file_buf [0:255];
reg [8*200-1:0] line;
integer fd, rc, nlines;
reg [127:0] val;

function [7:0] first_char(input [8*200-1:0] s);
    integer k;
    reg found;
    begin
        first_char = 0; found = 0;
        for (k = 199; k >= 0; k = k - 1)
            if (!found && s[k*8 +: 8] != 0 && s[k*8 +: 8] != " " &&
                s[k*8 +: 8] != "\t" && s[k*8 +: 8] != "\n" && s[k*8 +: 8] != "\r") begin
                first_char = s[k*8 +: 8]; found = 1;
            end
    end
endfunction

task read_bin_file(input [8*256-1:0] fname, input integer max, output integer count);
begin
    count = 0;
    fd = $fopen(fname, "r");
    if (fd == 0) begin
        $display("FATAL: cannot open %0s", fname);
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

task load_files;
begin
    if (!$value$plusargs("ACT=%s", act_file)) act_file = "activation.txt";
    if (!$value$plusargs("WGT=%s", wgt_file)) wgt_file = "weight.txt";
    if (!$value$plusargs("OUT=%s", out_file)) out_file = "out.txt";

    read_bin_file(act_file, len_nij, nlines);
    if (nlines != len_nij) begin $display("FATAL: %0s has %0d data lines, expected %0d", act_file, nlines, len_nij); $finish; end
    for (n = 0; n < len_nij; n = n + 1) act_word[n] = file_buf[n][bw*row-1:0];

    read_bin_file(wgt_file, len_kij*col, nlines);
    if (nlines != len_kij*col) begin $display("FATAL: %0s has %0d data lines, expected %0d", wgt_file, nlines, len_kij*col); $finish; end
    for (n = 0; n < len_kij*col; n = n + 1) wgt_word[n] = file_buf[n][bw*row-1:0];

    read_bin_file(out_file, len_onij, nlines);
    if (nlines != len_onij) begin $display("FATAL: %0s has %0d data lines, expected %0d", out_file, nlines, len_onij); $finish; end
    for (n = 0; n < len_onij; n = n + 1) out_word[n] = file_buf[n][col*psum_bw-1:0];

    for (n = 0; n < len_nij; n = n + 1)
        for (r = 0; r < row; r = r + 1)
            X[n][r] = act_word[n][r*bw +: bw];
    for (kij = 0; kij < len_kij; kij = kij + 1)
        for (c = 0; c < col; c = c + 1)
            for (r = 0; r < row; r = r + 1)
                W[kij][c][r] = wgt_word[kij*col + c][r*bw +: bw];
    for (o = 0; o < len_onij; o = o + 1)
        for (c = 0; c < col; c = c + 1) begin
            got = out_word[o][c*psum_bw +: psum_bw];
            out_gold[o][c] = got;
        end

    for (kij = 0; kij < len_kij; kij = kij + 1)
        for (n = 0; n < len_nij; n = n + 1)
            for (c = 0; c < col; c = c + 1) begin
                s = 0;
                for (r = 0; r < row; r = r + 1) begin
                    xv = X[n][r]; wv = W[kij][c][r];
                    s  = s + xv * wv;
                end
                psum_gold[kij][n][c] = s;
            end

    for (o = 0; o < len_onij; o = o + 1)
        for (c = 0; c < col; c = c + 1) begin
            s = 0;
            for (kij = 0; kij < len_kij; kij = kij + 1) begin
                s = s + psum_gold[kij][nij_of(o, kij)][c];
                part_gold[kij][o][c] = s;
            end
            raw_gold[o][c] = s;
        end

    file_mismatch = 0;
    for (o = 0; o < len_onij; o = o + 1)
        for (c = 0; c < col; c = c + 1) begin
            s = (raw_gold[o][c] < 0) ? 0 : raw_gold[o][c];
            if (s != out_gold[o][c]) begin
                file_mismatch = file_mismatch + 1;
                if (file_mismatch <= 8)
                    $display("FILE MISMATCH o %0d col %0d: out.txt %0d, conv(act,wgt) %0d",
                             o, c, out_gold[o][c], s);
            end
        end
    if (file_mismatch == 0)
        $display("Files loaded: out.txt == ReLU(conv(activation.txt, weight.txt)) for all %0d values",
                 len_onij*col);
    else begin
        errors = errors + file_mismatch;
        $display("ERROR: %0d out.txt values disagree with conv(activation, weight)", file_mismatch);
    end

    for (kij = 0; kij < len_kij; kij = kij + 1)
        for (ic = 0; ic < row; ic = ic + 1) begin
            t = kij*row + ic;
            for (c = 0; c < col; c = c + 1)
                os_wgt[t][c*bw +: bw] = W[kij][c][ic];
            for (p = 0; p < 2; p = p + 1)
                for (r = 0; r < row; r = r + 1)
                    os_act[p][t][r*bw +: bw] = X[nij_of(p*row + r, kij)][ic];
        end

    // zero activations: every X[nij][ic] goes through the 8 PEs of row ic once
    // per kij in WS; every OS stream entry goes through the 8 PEs of its row
    zX = 0;
    for (n = 0; n < len_nij; n = n + 1)
        for (r = 0; r < row; r = r + 1)
            if (X[n][r] == 0) zX = zX + 1;
    zOS = 0;
    for (p = 0; p < 2; p = p + 1)
        for (t = 0; t < OS_LEN; t = t + 1)
            for (r = 0; r < row; r = r + 1)
                if (os_act[p][t][r*bw +: bw] == 0) zOS = zOS + 1;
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

task xmem_to_ififo(input [10:0] base, input integer len);
begin
    for (t = 0; t < len + 1; t = t + 1) begin
        tick;
        if (t < len) begin CEN_xmem = 0; WEN_xmem = 1; A_xmem = base + t; end
        else         begin CEN_xmem = 1; WEN_xmem = 1; end
        ififo_wr = (t > 0);
    end
    tick; ififo_wr = 0; A_xmem = 0;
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

// WS: write activations once, then for each kij load weights and execute.
// Shared by the baseline and alpha 2 runs; the drain step differs.
task ws_load_kernel_and_execute(input integer k);
begin
    do_reset;
    for (t = 0; t < col; t = t + 1) begin
        tick; D_xmem = wgt_word[k*col + t]; WEN_xmem = 0; CEN_xmem = 0; A_xmem = W_BASE + t;
    end
    tick; WEN_xmem = 1; CEN_xmem = 1; A_xmem = 0;

    xmem_to_l0(W_BASE, col);
    tick; l0_rd = 1; load = 1;
    repeat (2*col - 1) tick;
    load = 0; l0_rd = 0;
    repeat (row + col + 4) tick;

    xmem_to_l0(11'd0, len_nij);
    tick; l0_rd = 1; execute = 1;
    repeat (len_nij) tick;
    l0_rd = 0; execute = 0;
    repeat (row + col + 4) tick;
end
endtask

task ws_write_activations;
begin
    for (t = 0; t < len_nij; t = t + 1) begin
        tick; D_xmem = act_word[t]; WEN_xmem = 0; CEN_xmem = 0; A_xmem = t;
    end
    tick; WEN_xmem = 1; CEN_xmem = 1; A_xmem = 0;
end
endtask

// ---------------------------------------------------------------- PMEM monitor
integer mc;
reg signed [psum_bw-1:0] m_got, m_exp;
always @(posedge clk) begin
    if (!reset && CEN_pmem_q == 1'b0 && WEN_pmem_q == 1'b1)
        pmem_reads = pmem_reads + 1;
    if (!reset && CEN_pmem_q == 1'b0 && WEN_pmem_q == 1'b0) begin
        pmem_writes = pmem_writes + 1;
        for (mc = 0; mc < col; mc = mc + 1) begin
            m_got = core_instance.pmem_in[mc*psum_bw +: psum_bw];
            if (pm_final) m_exp = raw_gold[A_pmem_q][mc];
            else          m_exp = psum_gold[A_pmem_q / len_nij][A_pmem_q % len_nij][mc];
            checks = checks + 1;
            if (m_got !== m_exp) begin
                errors = errors + 1;
                $display("[%0t] PMEM write ERROR addr %0d col %0d: got %0d expected %0d",
                         $time, A_pmem_q, mc, m_got, m_exp);
            end
        end
    end
end

// ---------------------------------------------------------------- alpha 2 pop monitor
// Mirrors psum_acc in software: the k-th pop of a kij is input pixel nij = k;
// it is kept iff it maps onto an output pixel, and its row must equal the
// golden per-kij psum.
integer a2_pops, a2_keeps, a2_kij;
integer e_oy, e_ox, e_keep, e_o;
reg     a2_mon = 0;
reg signed [psum_bw-1:0] pm_got, pm_exp;
always @(posedge clk) begin
    if (a2_mon && !reset && core_instance.corelet_instance.acc_pop) begin
        e_oy   = (a2_pops / ni_dim) - (a2_kij / k_dim);
        e_ox   = (a2_pops % ni_dim) - (a2_kij % k_dim);
        e_keep = (e_oy >= 0 && e_oy < no_dim && e_ox >= 0 && e_ox < no_dim);
        e_o    = e_oy * no_dim + e_ox;
        checks = checks + 1;
        if (core_instance.corelet_instance.acc_keep !== e_keep[0] ||
            (e_keep && core_instance.corelet_instance.acc_o_idx !== e_o[3:0])) begin
            errors = errors + 1;
            $display("[%0t] A2 MAP ERROR kij %0d nij %0d: keep %b o %0d, expected keep %0d o %0d",
                     $time, a2_kij, a2_pops, core_instance.corelet_instance.acc_keep,
                     core_instance.corelet_instance.acc_o_idx, e_keep, e_o);
        end
        for (mc = 0; mc < col; mc = mc + 1) begin
            pm_got = core_instance.corelet_instance.ofifo_out[mc*psum_bw +: psum_bw];
            pm_exp = psum_gold[a2_kij][a2_pops][mc];
            checks = checks + 1;
            if (pm_got !== pm_exp) begin
                errors = errors + 1;
                $display("[%0t] A2 POP ERROR kij %0d nij %0d col %0d: got %0d expected %0d",
                         $time, a2_kij, a2_pops, mc, pm_got, pm_exp);
            end
        end
        if (e_keep) a2_keeps = a2_keeps + 1;
        a2_pops = a2_pops + 1;
    end
end

// ---------------------------------------------------------------- minor alpha 2 monitor
// One monitor per PE. Counts, while a run is active and reset is low:
//   mac_ops   cycles with a valid MAC operand (inst_q[1])
//   mac_gated ... of which the activation was 0 and the MAC was gated (zero_q)
//   a_loads   a_q register writes (a_load enable)
//   tg_a/p/c  bit toggles of a_q (multiplier input), the 9b product, c_q
//   c_loads   OS accumulator writes (c_load enable, OS only)
// and checks that a gated MAC sends out_e = 0 and leaves a_q unchanged.
integer mac_ops, mac_gated, a_loads, c_loads, tg_a, tg_p, tg_c;
reg     mon_on = 0;

function integer popc(input [15:0] v);
    integer k;
    begin
        popc = 0;
        for (k = 0; k < 16; k = k + 1) popc = popc + (v[k] === 1'b1);   // x/z bits not counted
    end
endfunction

genvar gr, gc;
generate
for (gr = 1; gr <= row; gr = gr + 1) begin : mon_r
    for (gc = 1; gc <= col; gc = gc + 1) begin : mon_c
        wire [bw-1:0]      aq = core_instance.corelet_instance.mac_array_instance.row_num[gr].mac_row_instance.col_num[gc].mac_tile_instance.a_q;
        wire [bw-1:0]      oe = core_instance.corelet_instance.mac_array_instance.row_num[gr].mac_row_instance.col_num[gc].mac_tile_instance.out_e;
        wire [2*bw:0]      pr = core_instance.corelet_instance.mac_array_instance.row_num[gr].mac_row_instance.col_num[gc].mac_tile_instance.mac_instance.product;
        wire [psum_bw-1:0] cq = core_instance.corelet_instance.mac_array_instance.row_num[gr].mac_row_instance.col_num[gc].mac_tile_instance.c_q;
        wire [1:0]         iq = core_instance.corelet_instance.mac_array_instance.row_num[gr].mac_row_instance.col_num[gc].mac_tile_instance.inst_q;
        wire               zq = core_instance.corelet_instance.mac_array_instance.row_num[gr].mac_row_instance.col_num[gc].mac_tile_instance.zero_q;
        wire               al = core_instance.corelet_instance.mac_array_instance.row_num[gr].mac_row_instance.col_num[gc].mac_tile_instance.a_load;
        wire               cl = core_instance.corelet_instance.mac_array_instance.row_num[gr].mac_row_instance.col_num[gc].mac_tile_instance.c_load;
        wire               md = core_instance.corelet_instance.mac_array_instance.row_num[gr].mac_row_instance.col_num[gc].mac_tile_instance.mode;
        reg [bw-1:0]      a_prev = 0;
        reg [2*bw:0]      p_prev = 0;
        reg [psum_bw-1:0] c_prev = 0;
        reg               pv = 0;
        always @(posedge clk) begin
            if (reset)
                pv = 0;
            else if (mon_on) begin
                if (pv) begin
                    tg_a = tg_a + popc(aq ^ a_prev);
                    tg_p = tg_p + popc(pr ^ p_prev);
                    tg_c = tg_c + popc(cq ^ c_prev);
                end
                if (al) a_loads = a_loads + 1;
                if (md && cl) c_loads = c_loads + 1;
                if (iq[1]) begin
                    mac_ops = mac_ops + 1;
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
            a_prev = aq; p_prev = pr; c_prev = cq;
        end
    end
end
endgenerate

// ---------------------------------------------------------------- SFU readout
// reset SFU, read PMEM[addr], latch with one acc cycle, compare with out.txt[o]
task sfu_check_one(input [10:0] addr, input integer o_idx);
begin
    tick; reset = 1;
    tick; reset = 0;
    tick; CEN_pmem = 0; WEN_pmem = 1; A_pmem = addr;
    tick; CEN_pmem = 1; acc = 1;
    tick; acc = 0;
    repeat (2) tick;
    check_sfp(o_idx);
end
endtask

task check_sfp(input integer o_idx);
begin
    i = 0;
    for (c = 0; c < col; c = c + 1) begin
        got  = sfp_out[c*psum_bw +: psum_bw];
        expv = out_gold[o_idx][c];
        res_out[run_id][o_idx][c] = got;
        res_raw[run_id][o_idx][c] = sfp_raw[c];
        checks = checks + 1;
        if (got !== expv) begin
            i = 1; errors = errors + 1;
            $display("   col %0d: sfp_out %0d expected %0d", c, got, expv);
        end
    end
    if (i == 0) $display("%2d-th output featuremap Data matched! :D", o_idx);
    else        $display("%2d-th output featuremap Data ERROR!!", o_idx);
end
endtask

task begin_run(input integer id);
begin
    run_id = id; ran[id] = 1;
    err_base = errors; pmem_writes = 0; pmem_reads = 0;
    mac_ops = 0; mac_gated = 0; a_loads = 0; c_loads = 0; tg_a = 0; tg_p = 0; tg_c = 0;
    mon_on = 1;
    t0 = cyc;
end
endtask

task end_run;
begin
    run_cyc[run_id] = cyc - t0;
    run_err[run_id] = errors - err_base;
    run_pw[run_id]  = pmem_writes;
    run_pr[run_id]  = pmem_reads;
    mon_on = 0;
    st_ops[run_id] = mac_ops; st_g[run_id] = mac_gated; st_al[run_id] = a_loads;
    st_ta[run_id]  = tg_a;    st_tp[run_id] = tg_p;     st_cl[run_id] = c_loads;
    st_tc[run_id]  = tg_c;

    // gated MACs must match the zeros in the data exactly
    e_ops = (run_id % 3 == 2) ? 2*OS_LEN*row*col : len_kij*len_nij*row*col;
    e_g   = (run_id < 3) ? 0 : (run_id % 3 == 2) ? col*zOS : len_kij*col*zX;
    checks = checks + 2;
    if (mac_ops != e_ops || mac_gated != e_g) begin
        errors = errors + 1;
        $display("ZG ERROR %0s: %0d MAC ops / %0d gated, expected %0d / %0d",
                 run_name(run_id), mac_ops, mac_gated, e_ops, e_g);
    end else
        $display("%0s: %0d MAC ops, %0d gated (as predicted from the activation zeros)",
                 run_name(run_id), mac_ops, mac_gated);
    // OS: the accumulator is written only for ungated MACs
    if (run_id % 3 == 2) begin
        checks = checks + 1;
        if (c_loads != e_ops - e_g) begin
            errors = errors + 1;
            $display("ZG ERROR %0s: %0d c_q writes, expected %0d (one per ungated MAC)",
                     run_name(run_id), c_loads, e_ops - e_g);
        end
    end
    run_err[run_id] = errors - err_base;
end
endtask

// ================================================================ 1) WS baseline
task run_ws_base;
begin
    $display("################ WS baseline (otf_en = 0, zg_en = %0d) ################", zg);
    mode = 0; otf = 0; pm_final = 0;
    do_reset;
    begin_run(0 + 3*zg);
    ws_write_activations;
    for (kij = 0; kij < len_kij; kij = kij + 1) begin
        kij_i = kij;
        ws_load_kernel_and_execute(kij);
        if (ofifo_valid !== 1'b1) begin
            errors = errors + 1;
            $display("[%0t] BASE ERROR kij %0d: ofifo_valid low after execution", $time, kij);
        end
        ofifo_to_pmem(kij*len_nij, len_nij);
        repeat (3) tick;
        if (ofifo_valid !== 1'b0) begin
            errors = errors + 1;
            $display("[%0t] BASE ERROR kij %0d: ofifo_valid still high after drain", $time, kij);
        end
    end
    if (pmem_writes != len_kij*len_nij) begin
        errors = errors + 1;
        $display("BASE ERROR: %0d PMEM writes, expected %0d", pmem_writes, len_kij*len_nij);
    end

    $display("WS baseline: SFU accumulation (9 PMEM reads per pixel)");
    for (o = 0; o < len_onij; o = o + 1) begin
        tick; reset = 1;
        tick; reset = 0;
        for (j = 0; j < len_kij + 1; j = j + 1) begin
            tick;
            if (j < len_kij) begin CEN_pmem = 0; WEN_pmem = 1; A_pmem = j*len_nij + nij_of(o, j); end
            else             begin CEN_pmem = 1; WEN_pmem = 1; end
            acc = (j > 0);
        end
        tick; acc = 0;
        repeat (2) tick;
        check_sfp(o);
    end
    end_run;
end
endtask

// ================================================================ 2) WS alpha 2
task run_ws_alpha2;
begin
    $display("################ WS alpha 2 (otf_en = 1, zg_en = %0d) ################", zg);
    mode = 0; otf = 1; pm_final = 1;
    do_reset;
    begin_run(1 + 3*zg);
    ws_write_activations;
    for (kij = 0; kij < len_kij; kij = kij + 1) begin
        kij_i = kij;            // the psum_acc mapping uses this kij
        a2_kij = kij; a2_pops = 0; a2_keeps = 0; a2_mon = 1;
        ws_load_kernel_and_execute(kij);   // OFIFO drains itself during execute
        a2_mon = 0;

        if (ofifo_valid !== 1'b0) begin
            errors = errors + 1;
            $display("[%0t] A2 ERROR kij %0d: OFIFO not auto-drained", $time, kij);
        end
        if (a2_pops != len_nij || a2_keeps != len_onij) begin
            errors = errors + 1;
            $display("[%0t] A2 ERROR kij %0d: %0d pops / %0d kept, expected %0d / %0d",
                     $time, kij, a2_pops, a2_keeps, len_nij, len_onij);
        end
        // accumulator buffer == golden partial sum after this kij
        a = 0;
        for (o = 0; o < len_onij; o = o + 1)
            for (c = 0; c < col; c = c + 1) begin
                got = core_instance.corelet_instance.psum_acc_instance.buf_q[o][c*psum_bw +: psum_bw];
                checks = checks + 1;
                if (got !== part_gold[kij][o][c]) begin
                    a = a + 1; errors = errors + 1;
                    if (a <= 4)
                        $display("[%0t] A2 BUF ERROR after kij %0d o %0d col %0d: got %0d expected %0d",
                                 $time, kij, o, c, got, part_gold[kij][o][c]);
                end
            end
        $display("kij %0d: %0d pops, %0d kept, accumulator %0s", kij, a2_pops, a2_keeps,
                 (a == 0) ? "matches partial sum" : "MISMATCH");
    end
    if (pmem_writes != 0) begin
        errors = errors + 1;
        $display("A2 ERROR: %0d PMEM writes during compute, expected 0", pmem_writes);
    end

    // write the 16 finished outputs to PMEM[0..15]
    $display("WS alpha 2: write-back of 16 outputs, then SFU ReLU (1 PMEM read per pixel)");
    for (o = 0; o < len_onij; o = o + 1) begin
        tick; CEN_pmem = 0; WEN_pmem = 0; A_pmem = o; acc_wb = 1;
    end
    tick; CEN_pmem = 1; WEN_pmem = 1; A_pmem = 0; acc_wb = 0;
    tick;
    if (pmem_writes != len_onij) begin
        errors = errors + 1;
        $display("A2 ERROR: %0d PMEM writes, expected %0d", pmem_writes, len_onij);
    end

    for (o = 0; o < len_onij; o = o + 1)
        sfu_check_one(o, o);
    otf = 0;
    end_run;
end
endtask

// ================================================================ 3) OS
task run_os;
begin
    $display("################ OS (mode = 1, zg_en = %0d) ################", zg);
    mode = 1; otf = 0; pm_final = 1;
    do_reset;
    begin_run(2 + 3*zg);

    for (t = 0; t < OS_LEN; t = t + 1) begin
        tick; D_xmem = os_wgt[t]; WEN_xmem = 0; CEN_xmem = 0; A_xmem = W_BASE + t;
    end
    tick; WEN_xmem = 1; CEN_xmem = 1; A_xmem = 0;

    for (p = 0; p < 2; p = p + 1) begin
        if (p > 0) do_reset;
        for (t = 0; t < OS_LEN; t = t + 1) begin
            tick; D_xmem = os_act[p][t]; WEN_xmem = 0; CEN_xmem = 0; A_xmem = t;
        end
        tick; WEN_xmem = 1; CEN_xmem = 1; A_xmem = 0;

        xmem_to_ififo(W_BASE, OS_PRE);
        xmem_to_l0(11'd0, OS_PRE);

        for (t = 0; t < OS_LEN + 1; t = t + 1) begin
            tick;
            execute  = (t < OS_LEN);
            l0_rd    = (t < OS_LEN);
            ififo_rd = (t < OS_LEN);
            if (t < OS_REF) begin
                CEN_xmem = 0; WEN_xmem = 1; A_xmem = W_BASE + OS_PRE + t;
            end else if (t < 2*OS_REF) begin
                CEN_xmem = 0; WEN_xmem = 1; A_xmem = OS_PRE + (t - OS_REF);
            end else begin
                CEN_xmem = 1; WEN_xmem = 1; A_xmem = 0;
            end
            ififo_wr = (t >= 1)          && (t <= OS_REF);
            l0_wr    = (t >= OS_REF + 1) && (t <= 2*OS_REF);
        end
        execute = 0; l0_rd = 0; ififo_rd = 0; ififo_wr = 0; l0_wr = 0;

        repeat (row + col + 4) tick;
        if (ofifo_valid !== 1'b0) begin
            errors = errors + 1;
            $display("[%0t] OS ERROR pass %0d: OFIFO not empty before drain", $time, p);
        end
        tick; load = 1;
        repeat (row) tick;
        load = 0;
        repeat (2) tick;
        if (ofifo_valid !== 1'b1) begin
            errors = errors + 1;
            $display("[%0t] OS ERROR pass %0d: ofifo_valid low after drain", $time, p);
        end
        ofifo_to_pmem(p*row, row);
        repeat (3) tick;
        if (ofifo_valid !== 1'b0) begin
            errors = errors + 1;
            $display("[%0t] OS ERROR pass %0d: ofifo_valid still high after PMEM write", $time, p);
        end
    end
    if (pmem_writes != len_onij) begin
        errors = errors + 1;
        $display("OS ERROR: %0d PMEM writes, expected %0d", pmem_writes, len_onij);
    end

    $display("OS: SFU ReLU (1 PMEM read per pixel)");
    for (o = 0; o < len_onij; o = o + 1)
        sfu_check_one(o, o);
    end_run;
end
endtask

// ================================================================ compare
function real pct(input integer num, input integer den);
    pct = (den == 0) ? 0.0 : 100.0 * num / den;
endfunction

task compare_runs;
    integer raw_d, out_d, ref_id;
begin
    $display("");
    $display("################ Comparison ################");
    ref_id = -1;
    for (a = 0; a < 6; a = a + 1)
        if (ran[a] && ref_id < 0) ref_id = a;
    for (a = 0; a < 6; a = a + 1)
        if (ran[a] && a != ref_id) begin
            raw_d = 0; out_d = 0;
            for (o = 0; o < len_onij; o = o + 1)
                for (c = 0; c < col; c = c + 1) begin
                    if (res_raw[a][o][c] != res_raw[ref_id][o][c]) raw_d = raw_d + 1;
                    if (res_out[a][o][c] != res_out[ref_id][o][c]) out_d = out_d + 1;
                end
            errors = errors + raw_d + out_d;
            $display("%-13s vs %-13s: pre-ReLU mismatches %0d / %0d, post-ReLU mismatches %0d / %0d",
                     run_name(a), run_name(ref_id), raw_d, len_onij*col, out_d, len_onij*col);
        end

    // gating must not change timing or memory traffic
    for (a = 0; a < 3; a = a + 1)
        if (ran[a] && ran[a+3]) begin
            checks = checks + 1;
            if (run_cyc[a] != run_cyc[a+3] || run_pw[a] != run_pw[a+3] || run_pr[a] != run_pr[a+3]) begin
                errors = errors + 1;
                $display("ZG ERROR %0s: gating changed cycles or PMEM traffic", run_name(a));
            end
            // every gated MAC skips exactly one a_q write
            checks = checks + 1;
            if (st_al[a+3] != st_al[a] - st_g[a+3]) begin
                errors = errors + 1;
                $display("ZG ERROR %0s: a_q loads %0d -> %0d, expected %0d fewer (one per gated MAC)",
                         run_name(a), st_al[a], st_al[a+3], st_g[a+3]);
            end
        end

    $display("");
    $display("---------------- performance: alpha 1 (OS) and alpha 2 (on-the-fly accumulation) ----------------");
    $display("run            result   cycles   PMEM writes   PMEM reads");
    for (a = 0; a < 6; a = a + 1)
        if (ran[a])
            $display("%-13s  %-6s  %7d   %11d   %10d", run_name(a),
                     run_err[a] ? "FAIL" : "PASS", run_cyc[a], run_pw[a], run_pr[a]);
    if (ran[0] && ran[2])
        $display("alpha 1 (OS vs WS base)     : cycles %0d -> %0d (%0.1f%% fewer), PMEM accesses %0d -> %0d",
                 run_cyc[0], run_cyc[2], pct(run_cyc[0] - run_cyc[2], run_cyc[0]),
                 run_pw[0] + run_pr[0], run_pw[2] + run_pr[2]);
    if (ran[0] && ran[1])
        $display("alpha 2 (WS a2 vs WS base)  : cycles %0d -> %0d (%0.1f%% fewer), PMEM accesses %0d -> %0d",
                 run_cyc[0], run_cyc[1], pct(run_cyc[0] - run_cyc[1], run_cyc[0]),
                 run_pw[0] + run_pr[0], run_pw[1] + run_pr[1]);

    $display("");
    $display("---------------- minor alpha 2: zero-activation gating (MAC array activity) ----------------");
    $display("zero activations: WS stream %0d / %0d (%0.1f%%), OS stream %0d / %0d (%0.1f%%)",
             zX, len_nij*row, pct(zX, len_nij*row), zOS, 2*OS_LEN*row, pct(zOS, 2*OS_LEN*row));
    $display("run            MAC ops   gated  (  %%  )   a_q loads   a_q toggles   product toggles   c_q toggles   OS c_q writes");
    for (a = 0; a < 6; a = a + 1)
        if (ran[a]) begin
            if (a % 3 == 2)
                $display("%-13s  %7d   %5d  (%5.1f)   %9d   %11d   %15d   %11d   %13d", run_name(a),
                         st_ops[a], st_g[a], pct(st_g[a], st_ops[a]), st_al[a], st_ta[a], st_tp[a], st_tc[a], st_cl[a]);
            else
                $display("%-13s  %7d   %5d  (%5.1f)   %9d   %11d   %15d   %11d   %13s", run_name(a),
                         st_ops[a], st_g[a], pct(st_g[a], st_ops[a]), st_al[a], st_ta[a], st_tp[a], st_tc[a], "-");
        end
    for (a = 0; a < 3; a = a + 1)
        if (ran[a] && ran[a+3]) begin
            $display("gating on %-9s: a_q loads %0.1f%%, a_q toggles %0.1f%%, product toggles %0.1f%%, c_q toggles %0.1f%%%0s",
                     run_name(a),
                     pct(st_al[a+3] - st_al[a], st_al[a]), pct(st_ta[a+3] - st_ta[a], st_ta[a]),
                     pct(st_tp[a+3] - st_tp[a], st_tp[a]), pct(st_tc[a+3] - st_tc[a], st_tc[a]),
                     (a == 2) ? "" : "");
            if (a == 2)
                $display("                     OS c_q writes %0d -> %0d (%0.1f%%); cycles and PMEM traffic unchanged",
                         st_cl[a], st_cl[a+3], pct(st_cl[a+3] - st_cl[a], st_cl[a]));
            else
                $display("                     cycles and PMEM traffic unchanged");
        end
    $display("------------------------------------------------------------------------------------------------");
end
endtask

function [8*13-1:0] run_name(input integer id);
    case (id)
        0: run_name = "WS base";
        1: run_name = "WS alpha2";
        2: run_name = "OS";
        3: run_name = "WS base +ZG";
        4: run_name = "WS alpha2 +ZG";
        default: run_name = "OS +ZG";
    endcase
endfunction

// ---------------------------------------------------------------- main
initial begin
    errors = 0; checks = 0; cyc = 0; pmem_writes = 0; pmem_reads = 0;
    a2_pops = 0; a2_keeps = 0; a2_kij = 0;
    for (a = 0; a < 6; a = a + 1) begin ran[a] = 0; run_err[a] = 0; end

`ifdef DUMP
    $dumpfile("core_alphas_1_2_tb.vcd");
    $dumpvars(0, core_alphas_1_2_tb);
`endif

    if (!$value$plusargs("MODE=%s", mode_arg)) mode_arg = "all";

    load_files;

    if (!$value$plusargs("ZG=%s", zg_arg)) zg_arg = "both";

    for (zi = 0; zi < 2; zi = zi + 1)
        if ((zi == 0 && zg_arg != "on") || (zi == 1 && zg_arg != "off")) begin
            zg = zi;
            if (mode_arg == "base" || mode_arg == "all") run_ws_base;
            if (mode_arg == "a2"   || mode_arg == "all") run_ws_alpha2;
            if (mode_arg == "os"   || mode_arg == "all") run_os;
        end
    zg = 0;

    compare_runs;

    $display("==================================================");
    if (errors == 0) begin
        $display("############ No error detected ##############");
        $display("core_alphas_1_2_tb PASSED  (%0d checks)", checks);
    end else
        $display("core_alphas_1_2_tb FAILED  (%0d errors / %0d checks)", errors, checks);
    $display("==================================================");

    repeat (10) tick;
    $finish;
end

initial begin
    #50_000_000;
    $display("core_alphas_1_2_tb TIMEOUT");
    $finish;
end

endmodule
