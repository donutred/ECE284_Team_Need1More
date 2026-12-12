// psum_acc.v -- Alpha 2: hardware PSUM mapping with on-the-fly accumulation
//
// Sits behind the OFIFO in WS mode. Every time the OFIFO pops one row of
// psums (8 output channels for input pixel nij), this block works out which
// output pixel that psum belongs to for the current kernel offset kij, and
// adds it into a 16-entry accumulator buffer. Psums that do not land on an
// output pixel (20 of the 36 nij per kij) are dropped.
//
//   nij = ny*Hin + nx          (tracked with two counters, no divider)
//   kij = ki*K  + kj           (given by the instruction)
//   oy  = ny - ki,  ox = nx - kj
//   keep  when 0 <= oy < Hout and 0 <= ox < Hout     (stride 1)
//   o     = oy*Hout + ox
//
// kij == 0 overwrites the entry instead of adding, so the buffer never needs
// a clear between layers and survives the per-kij reset (only the nij
// counters are reset).
//
// Read port: rd_addr selects one 8-channel word (for the PMEM write-back).
module psum_acc #(
    parameter col     = 8,
    parameter psum_bw = 16,
    parameter Hin     = 6,     // input feature map width/height (padded)
    parameter Hout    = 4,     // output feature map width/height
    parameter K       = 3      // kernel width/height
)(
    input                         clk,
    input                         reset,
    input                         pop,        // OFIFO popped a row this cycle
    input  [3:0]                  kij,
    input  [col*psum_bw-1:0]      psum_in,    // OFIFO head (show-ahead)
    input  [$clog2(Hout*Hout)-1:0] rd_addr,
    output [col*psum_bw-1:0]      rd_data,
    output                        keep,       // this pop lands on an output pixel
    output [$clog2(Hout*Hout)-1:0] o_idx      // ... and which one
);

    localparam NW = $clog2(Hin);              // nx/ny counter width
    localparam HW = $clog2(Hout);             // oy/ox width when in range

    reg [NW-1:0] nx, ny;
    reg [col*psum_bw-1:0] buf_q [0:Hout*Hout-1];

    // kij -> (ki, kj); K = 3 so ki = kij/3 is a 2-level compare
    wire [1:0] ki = (kij >= 2*K) ? 2'd2 : (kij >= K) ? 2'd1 : 2'd0;
    wire [1:0] kj = kij - ki*K;

    // two's-complement offsets, one extra bit so a negative result shows in the MSB
    wire signed [NW:0] oy = ny - ki;
    wire signed [NW:0] ox = nx - kj;

    assign keep  = (oy >= 0) && (oy < Hout) && (ox >= 0) && (ox < Hout);
    assign o_idx = oy[HW-1:0] * Hout + ox[HW-1:0];

    assign rd_data = buf_q[rd_addr];

    // nij counters: advance one pixel per pop, wrap at the end of the map
    always @(posedge clk) begin
        if (reset) begin
            nx <= 0;
            ny <= 0;
        end
        else if (pop) begin
            if (nx == Hin-1) begin
                nx <= 0;
                ny <= (ny == Hin-1) ? 0 : ny + 1'b1;
            end
            else
                nx <= nx + 1'b1;
        end
    end

    // accumulate: 8 lanes of 16b adders; kij 0 loads instead of adding
    wire [col*psum_bw-1:0] cur_word = buf_q[o_idx];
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
        if (pop && keep)
            buf_q[o_idx] <= new_word;
    end

endmodule
