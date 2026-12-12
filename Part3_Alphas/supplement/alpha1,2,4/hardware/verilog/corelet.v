module corelet #(
    parameter row     = 8,
    parameter col     = 8,
    parameter bw      = 4,
    parameter psum_bw = 16
)(
    input  clk,
    input  reset,
    input  [41:0] inst,
    input  [row*bw-1:0] data_in,             // From XMEM -> L0
    input  [col*psum_bw-1:0] data_in_acc,    // From PMEM -> SFU
    output [col*psum_bw-1:0] data_out,       // From OFIFO or psum_acc -> PMEM
    output ofifo_valid,                      // From OFIFO -> core_tb
    output [col*psum_bw-1:0] sfp_data_out    // From SFU -> core_tb
);


    // Instruction Bits
    // Alpha 2 (WS only):
    //   inst[35]    otf_en : auto-drain OFIFO into psum_acc (on-the-fly accumulate)
    //   inst[36]    acc_wb : PMEM D <- psum_acc[A_pmem[3:0]] instead of the OFIFO
    //   inst[40:37] kij    : kernel offset of the current pass
    // Minor alpha 2:
    //   inst[41]    zg_en  : zero-activation gating in the MAC array (WS and OS)
    wire zg_en        = inst[41];
    wire [3:0] kij    = inst[40:37];
    wire acc_wb       = inst[36];
    wire otf_en       = inst[35];
    wire mode = inst[34]; //0= WS and 1 = OS
    wire acc_en   = inst[33];
    wire ofifo_rd = inst[6];
    wire ififo_wr = inst[5];
    wire ififo_rd = inst[4];
    wire l0_rd    = inst[3];
    wire l0_wr    = inst[2];
    wire execute  = inst[1];
    wire load     = inst[0];
    wire [1:0] inst_w = {execute, load};

    //tie up wires
    wire [row*bw-1:0]      l0_out;
    wire                   l0_ready;
    wire                   l0_full;

    wire [col*bw-1:0]      ififo_out;
    wire                   ififo_ready;
    wire                   ififo_full;

    wire [col*psum_bw-1:0] mac_in_n;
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

    //IFIFO (north weight fifo for OS)
    ififo #(
        .col(col),
        .bw (bw)
    ) ififo_instance (
        .clk     (clk),
        .reset   (reset),
        .wr      (ififo_wr),
        .rd      (ififo_rd),
        .in      (data_in),
        .out     (ififo_out),
        .o_ready (ififo_ready),
        .o_full  (ififo_full)
    );

    //PADDING: OS zero-extends 4-bit IFIFO lanes to 16-bit; WS ties to 0
    genvar i;
    generate
        for (i = 0; i < col; i = i + 1) begin : pad_in_n
            assign mac_in_n[i*psum_bw +: psum_bw] = (mode == 1'b1) ?
                {{(psum_bw-bw){1'b0}}, ififo_out[i*bw +: bw]} :
                {psum_bw{1'b0}};
        end
    endgenerate

    // MAC Array (WS/OS Reconfigurable)
    mac_array #(
        .bw      (bw),
        .psum_bw (psum_bw),
        .col     (col),
        .row     (row)
    ) mac_array_instance (
        .clk    (clk),
        .reset  (reset),
        .mode   (mode),
        .zg_en  (zg_en),
        .in_w   (l0_out),
        .in_n   (mac_in_n),
        .inst_w (inst_w),
        .out_s  (mac_out),
        .valid  (mac_valid)
    );

    // Alpha 2: auto-drain. In WS with otf_en, pop the OFIFO the same cycle
    // all 8 lanes hold a psum, and hand that row to psum_acc.
    wire                   otf_active = otf_en & ~mode;
    wire                   acc_pop    = otf_active & ofifo_valid;
    wire [col*psum_bw-1:0] ofifo_out;
    wire [col*psum_bw-1:0] acc_rd_data;
    wire                   acc_keep;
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

    // Alpha 2: PSUM mapping + on-the-fly accumulation buffer (16 x 128b)
    psum_acc #(
        .col     (col),
        .psum_bw (psum_bw),
        .Hin     (6),
        .Hout    (4),
        .K       (3)
    ) psum_acc_instance (
        .clk     (clk),
        .reset   (reset),
        .pop     (acc_pop),
        .kij     (kij),
        .psum_in (ofifo_out),
        .rd_addr (inst[23:20]),          // A_pmem[3:0]
        .rd_data (acc_rd_data),
        .keep    (acc_keep),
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