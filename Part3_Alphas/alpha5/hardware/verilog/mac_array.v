// mac_array.v -- Alpha 5: 2-bit / 4-bit activation mode
// Changes from Part1_Vanilla: new input a2b (2-bit activation mode), passed to every mac_row.
module mac_array (clk, reset, out_s, in_w, in_n, inst_w, valid, a2b);

parameter bw = 4;
parameter psum_bw = 16;
parameter col = 8;
parameter row = 8;

input clk, reset;
input a2b;   // Alpha 5: 2-bit activation mode
output [psum_bw*col-1:0] out_s;
input [row*bw-1:0] in_w;
input [1:0] inst_w;
input [psum_bw*col-1:0] in_n;
output [col-1:0] valid;

reg [2*row-1:0] inst_w_temp;
wire [psum_bw*col*(row+1)-1:0] temp;
wire [row*col-1:0] valid_temp;

assign temp[psum_bw*col-1:0] = in_n;
assign out_s = temp[psum_bw*col*(row+1)-1:psum_bw*col*row];
assign valid = valid_temp[row*col-1:row*col-col];

genvar i;
generate
for (i=1; i < row+1; i=i+1) begin: row_num
    mac_row #(.bw(bw), .psum_bw(psum_bw), .col(col)) mac_row_instance (
        .clk(clk),
        .reset(reset),
        .a2b(a2b),
        .in_w(in_w[bw*i-1:bw*(i-1)]),
        .inst_w(inst_w_temp[2*i-1:2*(i-1)]),
        .in_n(temp[psum_bw*col*i-1:psum_bw*col*(i-1)]),
        .out_s(temp[psum_bw*col*(i+1)-1:psum_bw*col*i]),
        .valid(valid_temp[col*i-1:col*(i-1)]));
end
endgenerate

integer j;
always @(posedge clk) begin
    inst_w_temp[1:0] <= inst_w;
    for (j=1; j < row; j=j+1)
        inst_w_temp[2*j +: 2] <= inst_w_temp[2*(j-1) +: 2];
end

endmodule
