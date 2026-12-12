// Created by prof. Mingu Kang @VVIP Lab in UCSD ECE department
// Please do not spread this code without permission
//
// Alpha 5: the 4b x 4b multiply is split into two 2b x 4b multiplies.
//   a = {a_hi, a_lo}, each 2 bits (unsigned)
//   4-bit mode (a2b = 0): a*b      = a_lo*b + (a_hi*b) << 2
//   2-bit mode (a2b = 1): a carries two 2-bit activations of different input
//                         channels; a_lo*b + a_hi*b2 (b2 = the PE's 2nd weight)
module mac (out, a, b, b2, a2b, c);

parameter bw = 4;
parameter psum_bw = 16;

output signed [psum_bw-1:0] out;
input         [bw-1:0] a;   // activation (unsigned), or two 2-bit activations
input  signed [bw-1:0] b;   // weight (channel of a_lo)
input  signed [bw-1:0] b2;  // 2nd weight (channel of a_hi, 2-bit mode only)
input                  a2b; // 1 = 2-bit activation mode
input  signed [psum_bw-1:0] c;

wire signed [2:0]    a_lo = {1'b0, a[1:0]};   // force unsigned
wire signed [2:0]    a_hi = {1'b0, a[3:2]};
wire signed [bw-1:0] b_hi = a2b ? b2 : b;

wire signed [bw+2:0] p_lo = a_lo * b;         // 3b x 4b -> 7b
wire signed [bw+2:0] p_hi = a_hi * b_hi;

wire signed [2*bw:0] product;
wire signed [psum_bw-1:0] psum;

assign product = a2b ? (p_lo + p_hi) : (p_lo + (p_hi <<< 2));

assign psum = product + c;
assign out = psum;

endmodule
