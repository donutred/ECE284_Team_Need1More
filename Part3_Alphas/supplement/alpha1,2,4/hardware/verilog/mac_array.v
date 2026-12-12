module mac_array (clk, reset, out_s, in_w, in_n, inst_w, valid, mode, zg_en);

parameter bw = 4;
parameter psum_bw = 16;
parameter col = 8;
parameter row = 8;

input  clk, reset, mode;
input  zg_en;  // Minor alpha 2: zero-activation gating
output [psum_bw*col-1:0] out_s;
input  [row*bw-1:0] in_w;
input  [1:0] inst_w;
input  [psum_bw*col-1:0] in_n;
output [col-1:0] valid;

reg  [2*row-1:0] inst_w_temp;
wire [psum_bw*col*(row+1)-1:0] temp;
wire [row*col-1:0] valid_temp;

// OS Drain Logic & Counter
wire drain_en = mode & inst_w[0];
reg  [$clog2(row)-1:0] drain_cnt;

assign temp[psum_bw*col-1:0] = in_n;

// Output Muxes:
//   WS (mode == 0): fixed to bottom row (row-1)
//   OS (mode == 1): selects row via drain_cnt; gates valid to 1 only during drain
assign out_s = (mode == 1'b0) ? temp[psum_bw*col*row +: psum_bw*col] :
                                temp[psum_bw*col*(drain_cnt + 1) +: psum_bw*col];

assign valid = (mode == 1'b0) ? valid_temp[row*col-1 : row*col-col] :
                                {col{drain_en}};

genvar i;
generate
  for (i = 1; i < row + 1; i = i + 1) begin : row_num
    mac_row #(.bw(bw), .psum_bw(psum_bw), .col(col)) mac_row_instance (
      .clk    (clk),
      .reset  (reset),
      .mode   (mode),
      .zg_en  (zg_en),
      .in_w   (in_w[bw*i-1 : bw*(i-1)]),
      .inst_w (inst_w_temp[2*i-1 : 2*(i-1)]),
      .in_n   (temp[psum_bw*col*i-1 : psum_bw*col*(i-1)]),
      .out_s  (temp[psum_bw*col*(i+1)-1 : psum_bw*col*i]),
      .valid  (valid_temp[col*i-1 : col*(i-1)])
    );
  end
endgenerate

integer j;
always @(posedge clk) begin
  if (reset) begin
    inst_w_temp <= {(2*row){1'b0}};
    drain_cnt   <= {$clog2(row){1'b0}};
  end
  else begin
    inst_w_temp[1:0] <= inst_w;
    for (j = 1; j < row; j = j + 1)
      inst_w_temp[2*j +: 2] <= inst_w_temp[2*(j-1) +: 2];

    if (drain_en)
      drain_cnt <= drain_cnt + 1'b1;
    else
      drain_cnt <= {$clog2(row){1'b0}};
  end
end

endmodule