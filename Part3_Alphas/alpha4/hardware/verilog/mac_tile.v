// mac_tile.v -- Alpha 4: zero-activation and zero-weight gating (WS)
//
// Changes from Part1_Vanilla: new input zg_en (inst[41]), registers zero_q and
// wz_q, the gated a_q write enable, and the out_e / out_s muxes.
//
// Zero-activation gating
//   An execute-phase activation of 0 is not loaded into a_q. a_q keeps its old
//   value (no register write, the multiplier input does not switch) and zero_q
//   is set instead. Everything that would have used a_q sees an exact 0:
//     out_e = 0           (the next PE still receives the real activation)
//     out_s = c_q         (a*b + c with a = 0)
//   Load-phase data (weights passing east) is never gated: gate_in includes
//   inst_w[1] (execute).
//
// Zero-weight gating (same zg_en bit)
//   wz_q is loaded with (weight == 0) on the same edge as b_q, during the
//   weight load. skip = zero activation OR zero weight drives the out_s
//   bypass. A zero weight does NOT hold a_q or zero out_e (the activation is
//   still needed further east) and does NOT stop b_q from being written.
//
// With zg_en = 0: gate_in = 0 and skip = zero_q = 0, so the tile behaves
// exactly like the vanilla one.
module mac_tile (clk, out_s, in_w, out_e, in_n, inst_w, inst_e, reset, zg_en);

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
input zg_en;           // Alpha 4: zero gating enable

reg [1:0] inst_q;
reg [bw-1:0] a_q;
reg [bw-1:0] b_q;
reg [psum_bw-1:0] c_q;
reg load_ready_q;
reg zero_q;            // Alpha 4: the activation held for this MAC is 0
reg wz_q;              // Alpha 4: b_q is 0 (loaded together with b_q)
wire [psum_bw-1:0] mac_out;

wire a_zero  = (in_w == {bw{1'b0}});
wire gate_in = zg_en & inst_w[1] & a_zero;          // zero activation arriving
wire a_load  = (inst_w[0] | inst_w[1]) & ~gate_in;  // a_q write enable
wire skip    = zero_q | (zg_en & wz_q);             // MAC contributes nothing

assign out_e = zero_q ? {bw{1'b0}} : a_q;
assign inst_e = inst_q;
assign out_s = skip ? c_q : mac_out;                // bypass the add when skipped

mac #(.bw(bw), .psum_bw(psum_bw)) mac_instance (
    .a(a_q), .b(b_q), .c(c_q), .out(mac_out));

always @(posedge clk) begin
    if (reset) begin
        inst_q <= 2'b00;
        load_ready_q <= 1'b1;
        a_q <= 0;
        b_q <= 0;
        c_q <= 0;
        zero_q <= 1'b0;
        wz_q <= 1'b0;
    end
    else begin
        c_q <= in_n;
        inst_q[1] <= inst_w[1];
        if (inst_w[0] | inst_w[1])
            zero_q <= gate_in;
        if (a_load)
            a_q <= in_w;
        if (inst_w[0] & load_ready_q) begin
            b_q <= in_w;
            wz_q <= (in_w == {bw{1'b0}});
            load_ready_q <= 1'b0;
        end
        if (load_ready_q == 1'b0)
            inst_q[0] <= inst_w[0];
    end
end

endmodule
