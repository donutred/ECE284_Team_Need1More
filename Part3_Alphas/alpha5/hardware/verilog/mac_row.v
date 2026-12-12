// mac_row.v -- Alpha 5: 2-bit / 4-bit activation mode
// Changes from Part1_Vanilla: new input a2b (2-bit activation mode), passed to every mac_tile.
module mac_row (clk, out_s, in_w, in_n, valid, inst_w, reset, a2b);

parameter bw = 4;
parameter psum_bw = 16;
parameter col = 8;

input clk, reset;
input a2b;   // Alpha 5: 2-bit activation mode
output [psum_bw*col-1:0] out_s;
output [col-1:0] valid;
input [bw-1:0] in_w;
input [1:0] inst_w;
input [psum_bw*col-1:0] in_n;

wire [(col+1)*bw-1:0] temp;
wire [2*(col+1)-1:0] inst_temp;

assign temp[bw-1:0] = in_w;
assign inst_temp[1:0] = inst_w;

genvar i;
generate
for (i=1; i < col+1; i=i+1) begin: col_num
    mac_tile #(.bw(bw), .psum_bw(psum_bw)) mac_tile_instance (
        .clk(clk),
        .reset(reset),
        .a2b(a2b),
        .in_w(temp[bw*i-1:bw*(i-1)]),
        .out_e(temp[bw*(i+1)-1:bw*i]),
        .inst_w(inst_temp[2*i-1:2*(i-1)]),
        .inst_e(inst_temp[2*(i+1)-1:2*i]),
        .in_n(in_n[psum_bw*i-1:psum_bw*(i-1)]),
        .out_s(out_s[psum_bw*i-1:psum_bw*(i-1)]));
    assign valid[i-1] = inst_temp[2*(i+1)-1];
end
endgenerate
endmodule
