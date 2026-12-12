// sfp.v -- Special Function Processor: accumulate + ReLU (baseline) and
//          output requantization (Alpha 3)
//
// Requantization turns each finished 16-bit output into the next layer's
// activation code:
//
//   q = min( (ReLU(psum) * M + 2^(S-1)) >> S , qmax )      qmax = 15 or 3
//
// where M / 2^S approximates  dx * dw / dx_next  (this layer's activation and
// weight scales over the next layer's activation scale). M (8b), S (5b) and the
// 2-bit clamp select are held in a config register that is loaded from the
// XMEM read bus (cfg_wr) and is NOT reset, so it survives the per-pixel SFU
// resets. q_out packs the 8 lanes as 4-bit codes, lane c at [4c+3:4c] -- the
// same layout as an activation word, ready to be written back as the next
// layer's input.
//
// Changes from Part1_Vanilla: parameter bw, ports cfg_wr / cfg_in / q_out, the
// config register and the per-lane multiply / round / shift / clamp. The
// accumulate + ReLU path (out) is unchanged.
module sfp #(
    parameter col     = 8,
    parameter psum_bw = 16,
    parameter bw      = 4
)(
    input  clk,
    input  reset,
    input  acc,
    input  [col*psum_bw-1:0] in,
    output [col*psum_bw-1:0] out,     // ReLU(psum), 16 bits per lane
    // Alpha 3: requantization
    input  cfg_wr,                    // load {q2b, S, M} from cfg_in
    input  [13:0] cfg_in,             // [13] q2b, [12:8] S, [7:0] M
    output [col*bw-1:0] q_out         // requantized codes, 4 bits per lane
);

    // requant config: no reset on purpose (see header)
    reg [7:0] rq_m;
    reg [4:0] rq_s;
    reg       rq_q2b;

    always @(posedge clk) begin
        if (cfg_wr)
            {rq_q2b, rq_s, rq_m} <= cfg_in;
    end

    wire [31:0] rq_rnd  = (rq_s == 5'd0) ? 32'd0 : (32'd1 << (rq_s - 5'd1));  // round to nearest
    wire [3:0]  rq_qmax = rq_q2b ? 4'd3 : 4'd15;

    genvar i;
    generate
        for (i = 0; i < col; i = i + 1) begin : sfp_lane
            reg signed [psum_bw-1:0] psum_q;
            wire signed [psum_bw-1:0] in_lane;
            wire [psum_bw-1:0] relu;
            wire [31:0] rq_prod, rq_shift;

            assign in_lane = in[(i+1)*psum_bw-1 : i*psum_bw];

            always @(posedge clk) begin
                if (reset)
                    psum_q <= {psum_bw{1'b0}};
                else if (acc)
                    psum_q <= psum_q + in_lane;
            end

            // ReLU on acc output (set to 0 if negative)
            assign relu = (psum_q[psum_bw-1] == 1'b1) ? {psum_bw{1'b0}} : psum_q;
            assign out[(i+1)*psum_bw-1 : i*psum_bw] = relu;

            // Alpha 3: 16b x 8b multiply, round, shift by S, clamp
            assign rq_prod  = relu * rq_m;
            assign rq_shift = (rq_prod + rq_rnd) >> rq_s;
            assign q_out[i*bw +: bw] = (rq_shift > rq_qmax) ? rq_qmax : rq_shift[bw-1:0];
        end
    endgenerate

endmodule
