module mac_tile (clk, out_s, in_w, out_e, in_n, inst_w, inst_e, reset, mode, zg_en);

parameter bw = 4;
parameter psum_bw = 16;

output [psum_bw-1:0] out_s;
input  [bw-1:0] in_w;
output [bw-1:0] out_e;
input  [1:0] inst_w;
output [1:0] inst_e;
input  [psum_bw-1:0] in_n;
input  clk;
input  reset;
input  mode;  // 0 = Weight Stationary (WS), 1 = Output Stationary (OS)
input  zg_en; // Minor alpha 2: zero-activation gating enable

reg  [1:0] inst_q;
reg  [bw-1:0] a_q;
reg  [bw-1:0] b_q;
reg  [psum_bw-1:0] c_q;
reg  load_ready_q;
reg  zero_q;          // Minor alpha 2: the activation held for this MAC is 0
wire [psum_bw-1:0] mac_out;

// ---------------------------------------------------------------------------
// Minor alpha 2: zero-activation gating
//   An execute-phase activation of 0 is not loaded into a_q. a_q keeps its old
//   value (no register write, multiplier input does not switch) and zero_q is
//   set instead. Everything that would have used a_q sees an exact 0:
//     out_e = 0              (the next PE still receives the real activation)
//     WS : out_s = c_q       (a*b + c with a = 0)
//     OS : c_q not written   (c_q + a*b with a = 0)
//   Load-phase data (WS weights passing east) is never gated.
//
//   Multiplier operand: in WS the weight b_q is stationary, so holding a_q
//   freezes the product. In OS b_q changes every cycle (weights stream
//   south), so a held nonzero a_q would keep the multiplier switching; there
//   the multiplier's activation input is forced to 0 instead (product = 0,
//   same switching as an ungated a = 0), while a_q itself still holds.
// ---------------------------------------------------------------------------
wire a_zero  = (in_w == {bw{1'b0}});
wire gate_in = zg_en & inst_w[1] & a_zero;          // zero activation arriving
wire a_load  = (inst_w[0] | inst_w[1]) & ~gate_in;  // a_q write enable
wire c_load  = (mode == 1'b0) ? 1'b1 : (inst_q[1] & ~zero_q);  // c_q write enable
wire [bw-1:0] mac_a = (mode & zero_q) ? {bw{1'b0}} : a_q;      // OS operand isolation

assign out_e  = zero_q ? {bw{1'b0}} : a_q;
assign inst_e = inst_q;

// WS: output mac_out (bypassed to c_q when the activation is 0)
// OS: pass zero-extended b_q south during execute (inst_q[1]==1),
//     and expose accumulated c_q on out_s once execution finishes for draining
assign out_s = (mode == 1'b0) ? (zero_q ? c_q : mac_out) :
               (inst_q[1]     ? {{(psum_bw-bw){1'b0}}, b_q} : c_q);

mac #(.bw(bw), .psum_bw(psum_bw)) mac_instance (
    .a(mac_a),
    .b(b_q),
    .c(c_q),
    .out(mac_out)
);

always @(posedge clk) begin
    if (reset) begin
        inst_q       <= 2'b00;
        load_ready_q <= 1'b1;
        a_q          <= {bw{1'b0}};
        b_q          <= {bw{1'b0}};
        c_q          <= {psum_bw{1'b0}};
        zero_q       <= 1'b0;
    end
    else begin
        inst_q[1] <= inst_w[1];

        if (inst_w[0] | inst_w[1])
            zero_q <= gate_in;
        if (a_load)
            a_q <= in_w;

        if (mode == 1'b0) begin
            //  Weight Stationary (WS)
            c_q <= in_n;
            if (inst_w[0] & load_ready_q) begin
                b_q          <= in_w;
                load_ready_q <= 1'b0;
            end
            if (load_ready_q == 1'b0)
                inst_q[0] <= inst_w[0];
        end
        else begin
            // Output Stationary (OS)
            // Latch weights streaming North -> South during execute
            if (inst_w[1])
                b_q <= in_n[bw-1:0];

            // Accumulate mac_out into c_q on the cycle a_q & b_q are valid;
            // skipped when the activation is 0 (c_q + 0 = c_q)
            if (c_load)
                c_q <= mac_out;

            // Pass inst_w[0] straight through (no WS load_ready_q gating)
            inst_q[0] <= inst_w[0];
        end
    end
end

endmodule
