// xmem_agen.v -- Alpha 2: XMEM read-address generator (new module) for the windowed schedule
//
// For kernel offset kij = (ki, kj) only a 4x4 window of the 6x6 input lands on an
// output pixel. While win_rd (inst[44]) is set, every XMEM read uses
//
//   addr = base + (oy + ki)*Hin + (ox + kj)
//
// instead of the instruction's A_xmem, where base = A_xmem (tile offset, held by
// the controller) and (oy, ox) is an internal raster counter over the 4x4 output
// that advances once per read. The 16 reads therefore come out in output order
// o = oy*Hout + ox, which is the order psum_acc's pop counter expects.
//
// Counter is reset by the per-kij reset and also wraps after Hout*Hout reads.
// Cost: two 2-bit counters, a 2-level kij decode, and one small adder tree
// (Hin = 6 is a constant multiply: (oy+ki)*6 = ((oy+ki)<<2) + ((oy+ki)<<1)).
module xmem_agen #(
    parameter aw   = 11,
    parameter Hin  = 6,        // input feature map width/height (padded)
    parameter Hout = 4,        // output feature map width/height
    parameter K    = 3         // kernel width/height
)(
    input           clk,
    input           reset,
    input           rd,        // win_rd & an XMEM read this cycle: advance
    input  [3:0]    kij,
    input  [aw-1:0] base,
    output [aw-1:0] addr
);

    localparam HW = $clog2(Hout);

    reg [HW-1:0] ox, oy;

    // kij -> (ki, kj); K = 3 so ki = kij/3 is a 2-level compare
    wire [1:0] ki = (kij >= 2*K) ? 2'd2 : (kij >= K) ? 2'd1 : 2'd0;
    wire [1:0] kj = kij - ki*K;

    wire [3:0] iy = oy + ki;       // input row    0..5
    wire [3:0] ix = ox + kj;       // input column 0..5

    assign addr = base + iy*Hin + ix;

    always @(posedge clk) begin
        if (reset) begin
            ox <= 0;
            oy <= 0;
        end
        else if (rd) begin
            if (ox == Hout-1) begin
                ox <= 0;
                oy <= (oy == Hout-1) ? {HW{1'b0}} : oy + 1'b1;
            end
            else
                ox <= ox + 1'b1;
        end
    end

endmodule
