// psum_acc.v -- Alpha 2: on-the-fly accumulation buffer (new module)
//
// Sits behind the OFIFO. In the baseline, all 36 input pixels nij are executed
// for every kernel offset kij and all 36 psum rows are written to PMEM; 20 of
// them never contribute to an output.
//
// With Alpha 2 only the 16 input pixels needed for the current kij are executed
// -- a 4x4 window of the 6x6 input shifted by (ki, kj). Their XMEM addresses come
// from xmem_agen.v (core.v) while win_rd = inst[44] is set:
//
//   nij = (oy + ki)*Hin + (ox + kj),   oy, ox = 0..Hout-1,  o = oy*Hout + ox
//
// issued in output order o = 0..15. Every OFIFO pop is therefore kept, and the
// output index is just a pop counter.
//
// kij == 0 overwrites the entry instead of adding, so the buffer never needs a
// clear between layers and survives the per-kij reset (only the counter is
// reset).
//
// Read port: rd_addr selects one 8-channel word (for the PMEM write-back).
module psum_acc #(
    parameter col     = 8,
    parameter psum_bw = 16,
    parameter Hout    = 4      // output feature map width/height
)(
    input                          clk,
    input                          reset,
    input                          pop,        // OFIFO popped a row this cycle
    input  [3:0]                   kij,
    input  [col*psum_bw-1:0]       psum_in,    // OFIFO head (show-ahead)
    input  [$clog2(Hout*Hout)-1:0] rd_addr,
    output [col*psum_bw-1:0]       rd_data,
    output [$clog2(Hout*Hout)-1:0] o_idx       // output pixel of the current pop
);

    localparam NO = Hout*Hout;
    localparam OW = $clog2(NO);

    reg [OW-1:0]          o_q;
    reg [col*psum_bw-1:0] buf_q [0:NO-1];

    assign o_idx   = o_q;
    assign rd_data = buf_q[rd_addr];

    // output counter: one output pixel per pop, wraps after the last one
    always @(posedge clk) begin
        if (reset)
            o_q <= 0;
        else if (pop)
            o_q <= (o_q == NO-1) ? {OW{1'b0}} : o_q + 1'b1;
    end

    // accumulate: 8 lanes of 16b adders; kij 0 loads instead of adding
    wire [col*psum_bw-1:0] cur_word = buf_q[o_q];
    wire [col*psum_bw-1:0] new_word;

    genvar c;
    generate
        for (c = 0; c < col; c = c + 1) begin : lane
            assign new_word[c*psum_bw +: psum_bw] =
                (kij == 4'd0) ? psum_in[c*psum_bw +: psum_bw]
                              : cur_word[c*psum_bw +: psum_bw] + psum_in[c*psum_bw +: psum_bw];
        end
    endgenerate

    // no reset on the buffer itself
    always @(posedge clk) begin
        if (pop)
            buf_q[o_q] <= new_word;
    end

endmodule
