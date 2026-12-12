// Created by prof. Mingu Kang @VVIP Lab in UCSD ECE department
// Please do not spread this code without permission 
// Alpha 2: added `pop`, an unregistered read used for auto-drain. The corelet
// drives pop = otf & o_valid, so all lanes pop together, only when every lane
// holds data (no lane can be over-read and fall out of nij alignment).
module ofifo (clk, in, out, rd, pop, wr, o_full, reset, o_ready, o_valid);

  parameter col  = 8;
  parameter bw = 4;

  input  clk;
  input  [col-1:0] wr;
  input  rd;
  input  pop;
  input  reset;
  input  [col*bw-1:0] in;
  output [col*bw-1:0] out;
  output o_full;
  output o_ready;
  output o_valid;

  wire [col-1:0] empty;
  wire [col-1:0] full;
  reg  rd_en;
  
  genvar i;

  assign o_ready = ~(|full);
  assign o_full  = |full;
  assign o_valid = ~(|empty);

  generate
  for (i=0; i<col ; i=i+1) begin : col_num
      fifo_depth64 #(.bw(bw)) fifo_instance (
	      .rd_clk(clk),
	      .wr_clk(clk),
	      .rd(rd_en | pop),
	      .wr(wr[i]),
        .o_empty(empty[i]),
        .o_full(full[i]),
	      .in(in[(i+1)*bw-1 : i*bw]),
	      .out(out[(i+1)*bw-1 : i*bw]),
        .reset(reset));
  end
  endgenerate


  always @ (posedge clk) begin
   if (reset) begin
      rd_en <= 0;
   end
   else
      rd_en <= rd;
  end

endmodule