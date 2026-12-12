// mac_tile.v -- Alpha 5: 2-bit / 4-bit activation mode (WS)
//
// Changes from Part1_Vanilla: new input a2b (inst[43]), a second weight
// register b2_q with its own load flag load2_ready_q, and the mac instance
// takes b2 / a2b.
//
// In 2-bit mode each activation word lane carries two 2-bit activations of
// different input channels {a_hi, a_lo}. The PE keeps two weights: the first
// weight that reaches it goes to b_q (channel of a_lo), the second to b2_q
// (channel of a_hi), and only then does it pass weights further east. The MAC
// computes a_lo*b + a_hi*b2 (mac.v), so one pass covers 16 input channels.
//
// With a2b = 0 the tile behaves exactly like the vanilla one.
module mac_tile (clk, out_s, in_w, out_e, in_n, inst_w, inst_e, reset, a2b);

parameter bw = 4;
parameter psum_bw = 16;

output [psum_bw-1:0] out_s;
input [bw-1:0] in_w;
output [bw-1:0] out_e;
input [1:0] inst_w;
output [1:0] inst_e;
input [psum_bw-1:0] in_n;
input clk;
input reset;
input a2b;             // Alpha 5: 2-bit activation mode

reg [1:0] inst_q;
reg [bw-1:0] a_q;
reg [bw-1:0] b_q;
reg [bw-1:0] b2_q;     // Alpha 5: 2nd weight (input channel of the upper 2 bits)
reg [psum_bw-1:0] c_q;
reg load_ready_q;
reg load2_ready_q;     // Alpha 5: b2_q not loaded yet
wire [psum_bw-1:0] mac_out;

assign out_e = a_q;
assign inst_e = inst_q;
assign out_s = mac_out;

mac #(.bw(bw), .psum_bw(psum_bw)) mac_instance (
    .a(a_q), .b(b_q), .b2(b2_q), .a2b(a2b), .c(c_q), .out(mac_out));

always @(posedge clk) begin
    if (reset) begin
        inst_q <= 2'b00;
        load_ready_q <= 1'b1;
        load2_ready_q <= 1'b1;
        a_q <= 0;
        b_q <= 0;
        b2_q <= 0;
        c_q <= 0;
    end
    else begin
        c_q <= in_n;
        inst_q[1] <= inst_w[1];
        if (inst_w[0] | inst_w[1])
            a_q <= in_w;
        // keep the first weight (b_q); in 2-bit mode also the second (b2_q)
        if (inst_w[0] & load_ready_q) begin
            b_q <= in_w;
            load_ready_q <= 1'b0;
        end
        else if (inst_w[0] & a2b & load2_ready_q) begin
            b2_q <= in_w;
            load2_ready_q <= 1'b0;
        end
        // pass the load east only once this PE holds all its weights
        if (load_ready_q == 1'b0 && (load2_ready_q == 1'b0 || !a2b))
            inst_q[0] <= inst_w[0];
    end
end

endmodule
