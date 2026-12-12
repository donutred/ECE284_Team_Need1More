// corelet.v -- Alpha 3: SFU requantization
//
// Changes from Part1_Vanilla:
//   * inst widened to [44:0].
//   * rq_cfg = inst[42]: latch the requant config {q2b, S, M} = data_in[13:0]
//     (the XMEM read bus) into the SFU.
//   * new output sfp_q_out (requantized codes from sfp.v).
module corelet #(
    parameter row     = 8,
    parameter col     = 8,
    parameter bw      = 4,
    parameter psum_bw = 16
)(
    input  clk,
    input  reset,
    input  [44:0] inst,
    input  [row*bw-1:0] data_in,             // From XMEM -> L0 (and requant config)
    input  [col*psum_bw-1:0] data_in_acc,    // From PMEM -> SFU
    output [col*psum_bw-1:0] data_out,       // From OFIFO -> PMEM
    output ofifo_valid,                      // From OFIFO -> core_tb
    output [col*psum_bw-1:0] sfp_data_out,   // From SFU -> core_tb
    output [col*bw-1:0]      sfp_q_out       // Alpha 3: requantized codes
);


    // Instruction Bits
    // Alpha 3:
    //   inst[42]    rq_cfg : load requant config {q2b, S, M} = XMEM Q[13:0] into the SFU
    wire rq_cfg   = inst[42];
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

    //OFIFO
    ofifo #(
        .col(col),
        .bw (psum_bw)
    ) ofifo_instance (
        .clk     (clk),
        .reset   (reset),
        .wr      (mac_valid),
        .rd      (ofifo_rd),
        .in      (mac_out),
        .out     (data_out),
        .o_ready (ofifo_ready),
        .o_full  (ofifo_full),
        .o_valid (ofifo_valid)
    );

    // SFU Row (accumulate + ReLU + Alpha 3 requantization)
    sfp #(
        .col     (col),
        .psum_bw (psum_bw),
        .bw      (bw)
    ) sfp_instance (
        .clk   (clk),
        .reset (reset),
        .acc   (acc_en),
        .in    (data_in_acc),
        .out   (sfp_data_out),
        .cfg_wr(rq_cfg),
        .cfg_in(data_in[13:0]),        // XMEM read bus
        .q_out (sfp_q_out)
    );

endmodule
