// corelet.v -- Alpha 2: on-the-fly psum accumulation with windowed XMEM reads
//
// Changes from Part1_Vanilla:
//   * inst widened to [44:0] (inst[44] win_rd is used in core.v).
//   * otf_en = inst[35]: when set, the OFIFO is popped automatically (acc_pop)
//     as soon as all 8 lanes hold a psum, and that row goes to psum_acc.
//   * psum_acc instance (16 x 128b accumulation buffer, one entry per output).
//   * acc_wb = inst[36]: PMEM write data comes from psum_acc[A_pmem[3:0]]
//     instead of the OFIFO (write-back of the 16 finished outputs).
module corelet #(
    parameter row     = 8,
    parameter col     = 8,
    parameter bw      = 4,
    parameter psum_bw = 16
)(
    input  clk,
    input  reset,
    input  [44:0] inst,
    input  [row*bw-1:0] data_in,             // From XMEM -> L0
    input  [col*psum_bw-1:0] data_in_acc,    // From PMEM -> SFU
    output [col*psum_bw-1:0] data_out,       // From OFIFO or psum_acc -> PMEM
    output ofifo_valid,                      // From OFIFO -> core_tb
    output [col*psum_bw-1:0] sfp_data_out    // From SFU -> core_tb
);


    // Instruction Bits
    // Alpha 2:
    //   inst[35]    otf_en : auto-drain OFIFO into psum_acc (on-the-fly accumulate)
    //   inst[36]    acc_wb : PMEM D <- psum_acc[A_pmem[3:0]] instead of the OFIFO
    //   inst[40:37] kij    : kernel offset of the current pass
    wire [3:0] kij    = inst[40:37];
    wire acc_wb       = inst[36];
    wire otf_en       = inst[35];
    wire acc_en   = inst[33];
    wire ofifo_rd = inst[6];
    wire l0_rd    = inst[3];
    wire l0_wr    = inst[2];
    wire execute  = inst[1];
    wire load     = inst[0];
    wire [1:0] inst_w = {execute, load};

    //tie up wires
    wire [row*bw-1:0]      l0_out;
    wire                   l0_ready;
    wire                   l0_full;

    wire [col*psum_bw-1:0] mac_out;
    wire [col-1:0]         mac_valid;

    wire                   ofifo_ready;
    wire                   ofifo_full;

    //L0 Input/Weight FIFO
    l0 #(
        .row(row),
        .bw(bw)
    ) l0_instance (
        .clk     (clk),
        .reset   (reset),
        .wr      (l0_wr),
        .rd      (l0_rd),
        .in      (data_in),
        .out     (l0_out),
        .o_ready (l0_ready),
        .o_full  (l0_full)
    );

    // MAC Array (WS)
    mac_array #(
        .bw      (bw),
        .psum_bw (psum_bw),
        .col     (col),
        .row     (row)
    ) mac_array_instance (
        .clk    (clk),
        .reset  (reset),
        .in_w   (l0_out),
        .in_n   ({(col*psum_bw){1'b0}}),
        .inst_w (inst_w),
        .out_s  (mac_out),
        .valid  (mac_valid)
    );

    // Alpha 2: auto-drain. With otf_en, pop the OFIFO the same cycle all 8
    // lanes hold a psum, and hand that row to psum_acc.
    wire                   acc_pop = otf_en & ofifo_valid;
    wire [col*psum_bw-1:0] ofifo_out;
    wire [col*psum_bw-1:0] acc_rd_data;
    wire [3:0]             acc_o_idx;

    //OFIFO
    ofifo #(
        .col(col),
        .bw (psum_bw)
    ) ofifo_instance (
        .clk     (clk),
        .reset   (reset),
        .wr      (mac_valid),
        .rd      (ofifo_rd),
        .pop     (acc_pop),
        .in      (mac_out),
        .out     (ofifo_out),
        .o_ready (ofifo_ready),
        .o_full  (ofifo_full),
        .o_valid (ofifo_valid)
    );

    // Alpha 2: on-the-fly accumulation buffer (16 x 128b). Windowed schedule:
    // only the 16 input pixels that land on an output are executed per kij,
    // in output order, so every pop is kept and o_idx is a pop counter.
    psum_acc #(
        .col     (col),
        .psum_bw (psum_bw),
        .Hout    (4)
    ) psum_acc_instance (
        .clk     (clk),
        .reset   (reset),
        .pop     (acc_pop),
        .kij     (kij),
        .psum_in (ofifo_out),
        .rd_addr (inst[23:20]),          // A_pmem[3:0]
        .rd_data (acc_rd_data),
        .o_idx   (acc_o_idx)
    );

    // PMEM write data: finished outputs from psum_acc, or raw OFIFO rows
    assign data_out = acc_wb ? acc_rd_data : ofifo_out;

    // SFU Row
    sfp #(
        .col     (col),
        .psum_bw (psum_bw)
    ) sfp_instance (
        .clk   (clk),
        .reset (reset),
        .acc   (acc_en),
        .in    (data_in_acc),
        .out   (sfp_data_out)
    );

endmodule
