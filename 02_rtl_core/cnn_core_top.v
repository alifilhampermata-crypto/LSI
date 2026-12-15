`timescale 1ns / 1ps

module cnn_core_top #(
    parameter MEM_PATH = ""
)(
    input  wire               clk,
    input  wire               rst,
    // Antarmuka tulis piksel input (3072 byte: c=0..2, r=0..31, col=0..31)
    input  wire               in_we,
    input  wire [11:0]        in_addr,
    input  wire signed [7:0]  in_data,
    // Kontrol inferensi & keluaran
    input  wire               start,
    output reg                done,
    output reg  [1:0]         pred_class,
    output reg  signed [7:0]  logit0,
    output reg  signed [7:0]  logit1,
    output reg  signed [7:0]  logit2,
    output reg  signed [7:0]  logit3,
    output reg  [31:0]        cycle_count
);

    // =========================================================================
    // 1. MEMORI BOBOT & BIAS (BLOCK ROM TERKUANTISASI INT8 & INT32)
    // =========================================================================
    (* rom_style = "distributed" *) reg signed [7:0]  w1_mem [0:215];    // 8 x 3 x 3 x 3
    (* rom_style = "distributed" *) reg signed [31:0] b1_mem [0:7];
    (* rom_style = "block" *)       reg signed [7:0]  w2_mem [0:1151];   // 16 x 8 x 3 x 3
    (* rom_style = "distributed" *) reg signed [31:0] b2_mem [0:15];
    (* rom_style = "block" *)       reg signed [7:0]  w3_mem [0:3455];   // 24 x 16 x 3 x 3
    (* rom_style = "distributed" *) reg signed [31:0] b3_mem [0:23];
    (* rom_style = "block" *)       reg signed [7:0]  w4_mem [0:12287];  // 32 x 384
    (* rom_style = "distributed" *) reg signed [31:0] b4_mem [0:31];
    (* rom_style = "distributed" *) reg signed [7:0]  w5_mem [0:127];    // 4 x 32
    (* rom_style = "distributed" *) reg signed [31:0] b5_mem [0:3];

    initial begin
        $readmemh({MEM_PATH, "w1.mem"}, w1_mem);
        $readmemh({MEM_PATH, "b1.mem"}, b1_mem);
        $readmemh({MEM_PATH, "w2.mem"}, w2_mem);
        $readmemh({MEM_PATH, "b2.mem"}, b2_mem);
        $readmemh({MEM_PATH, "w3.mem"}, w3_mem);
        $readmemh({MEM_PATH, "b3.mem"}, b3_mem);
        $readmemh({MEM_PATH, "w4.mem"}, w4_mem);
        $readmemh({MEM_PATH, "b4.mem"}, b4_mem);
        $readmemh({MEM_PATH, "w5.mem"}, w5_mem);
        $readmemh({MEM_PATH, "b5.mem"}, b5_mem);
    end

    // =========================================================================
    // 2. PING-PONG FEATURE MAP BUFFER (BLOCK RAM)
    // =========================================================================
    (* ram_style = "block" *) reg signed [7:0] buf_a [0:3071]; // Input (3072) -> Pool2 (1024) -> FC1 (32)
    (* ram_style = "block" *) reg signed [7:0] buf_b [0:2047]; // Pool1 (2048) -> Pool3 (384)

    // =========================================================================
    // 3. STATE MACHINE & REGISTER KONTROL LAYER
    // =========================================================================
    localparam S_IDLE        = 4'd0,
               S_LAYER_SETUP = 4'd1,
               S_INIT_PIXEL  = 4'd2,
               S_CONV_RUN    = 4'd3,
               S_CONV_DRAIN  = 4'd4,
               S_CONV_DRAIN2 = 4'd5,
               S_CONV_POST   = 4'd6,
               S_FC_INIT     = 4'd7,
               S_FC_RUN      = 4'd8,
               S_FC_DRAIN    = 4'd9,
               S_FC_DRAIN2   = 4'd10,
               S_FC_POST     = 4'd11,
               S_ARGMAX      = 4'd12;

    reg [3:0] state;
    reg [2:0] layer_id;

    // Parameter konfigurasi layer aktif
    reg        is_conv;
    reg        in_buf_sel; // 0: baca buf_a, tulis buf_b | 1: baca buf_b, tulis buf_a
    reg [8:0]  cin_cfg;
    reg [5:0]  cout_cfg;
    reg [5:0]  in_h_cfg;
    reg [5:0]  in_w_cfg;
    reg [4:0]  pool_h_cfg;
    reg [4:0]  pool_w_cfg;
    reg [3:0]  shift_cfg;

    // Pointer bobot tanpa pengali
    reg [13:0] filter_w_stride;
    reg [13:0] co_w_base;
    reg [13:0] w_ptr;

    // Pencacah iterasi
    reg [5:0]  co;
    reg [4:0]  pr, pc;
    reg [1:0]  sub;
    reg [8:0]  ci;
    reg [1:0]  kh, kw;

    // Register Pipeline 3-Tahap (BRAM Read -> Operand Reg -> MAC Accumulate)
    reg signed [31:0] acc;
    reg               pipe_valid;
    reg               pipe_valid_d2;
    reg               is_pad_d1;
    reg               in_buf_sel_d1;
    reg [2:0]         layer_id_d1;
    reg signed [7:0]  act_d2;
    reg signed [7:0]  w_d2;
    reg signed [7:0]  pool_max;

    // =========================================================================
    // 4. PENGALAMATAN BIT-SHIFT (TANPA PENGALI) & AKSES BRAM SINKRON
    // =========================================================================
    wire signed [6:0] coord_r = $signed({1'b0, pr, sub[1]}) + $signed({5'd0, kh}) - 7'sd1;
    wire signed [6:0] coord_c = $signed({1'b0, pc, sub[0]}) + $signed({5'd0, kw}) - 7'sd1;
    wire is_pad = (coord_r < 7'sd0) || (coord_r >= $signed({1'b0, in_h_cfg})) ||
                  (coord_c < 7'sd0) || (coord_c >= $signed({1'b0, in_w_cfg}));

    reg [11:0] conv_in_addr;
    always @(*) begin
        case (layer_id)
            3'd0:    conv_in_addr = {ci[1:0], coord_r[4:0], coord_c[4:0]};
            3'd1:    conv_in_addr = {1'b0, ci[2:0], coord_r[3:0], coord_c[3:0]};
            default: conv_in_addr = {2'b00, ci[3:0], coord_r[2:0], coord_c[2:0]};
        endcase
    end

    wire [11:0] buf_a_raddr = is_conv ? conv_in_addr       : {3'd0, ci};
    wire [10:0] buf_b_raddr = is_conv ? conv_in_addr[10:0] : {2'd0, ci};

    reg signed [7:0] buf_a_rdata;
    reg signed [7:0] buf_b_rdata;
    reg signed [7:0] w1_rdata, w2_rdata, w3_rdata, w4_rdata, w5_rdata;

    always @(posedge clk) begin
        buf_a_rdata <= buf_a[buf_a_raddr];
        buf_b_rdata <= buf_b[buf_b_raddr];
        w1_rdata    <= w1_mem[w_ptr[7:0]];
        w2_rdata    <= w2_mem[w_ptr[10:0]];
        w3_rdata    <= w3_mem[w_ptr[11:0]];
        w4_rdata    <= w4_mem[w_ptr[13:0]];
        w5_rdata    <= w5_mem[w_ptr[6:0]];
    end

    reg signed [31:0] cur_bias;
    always @(*) begin
        case (layer_id)
            3'd0:    cur_bias = b1_mem[co[2:0]];
            3'd1:    cur_bias = b2_mem[co[3:0]];
            3'd2:    cur_bias = b3_mem[co[4:0]];
            3'd3:    cur_bias = b4_mem[co[4:0]];
            default: cur_bias = b5_mem[co[1:0]];
        endcase
    end

    wire signed [7:0] cur_act = is_pad_d1 ? 8'sd0 : (in_buf_sel_d1 ? buf_b_rdata : buf_a_rdata);
    reg  signed [7:0] cur_w;
    always @(*) begin
        case (layer_id_d1)
            3'd0:    cur_w = w1_rdata;
            3'd1:    cur_w = w2_rdata;
            3'd2:    cur_w = w3_rdata;
            3'd3:    cur_w = w4_rdata;
            default: cur_w = w5_rdata;
        endcase
    end

    wire signed [31:0] shifted_acc = acc >>> shift_cfg;
    wire signed [7:0]  relu_sat    = (shifted_acc < 32'sd0)   ? 8'sd0 :
                                     (shifted_acc > 32'sd127) ? 8'sd127 : shifted_acc[7:0];
    wire signed [7:0]  linear_sat  = (shifted_acc < -32'sd128) ? -8'sd128 :
                                     (shifted_acc >  32'sd127) ?  8'sd127 : shifted_acc[7:0];

    wire signed [7:0] next_pool_max = (sub == 2'd0 || relu_sat > pool_max) ? relu_sat : pool_max;

    reg [11:0] pool_out_addr;
    always @(*) begin
        case (layer_id)
            3'd0:    pool_out_addr = {1'b0, co[2:0], pr[3:0], pc[3:0]};
            3'd1:    pool_out_addr = {2'b00, co[3:0], pr[2:0], pc[2:0]};
            default: pool_out_addr = {3'b000, co[4:0], pr[1:0], pc[1:0]};
        endcase
    end

    reg               buf_a_we;
    reg  [11:0]       buf_a_waddr;
    reg  signed [7:0] buf_a_wdata;

    always @(*) begin
        buf_a_we    = 1'b0;
        buf_a_waddr = 12'd0;
        buf_a_wdata = 8'sd0;
        if (state == S_IDLE && in_we) begin
            buf_a_we    = 1'b1;
            buf_a_waddr = in_addr;
            buf_a_wdata = in_data;
        end else if (state == S_CONV_POST && sub == 2'd3 && in_buf_sel == 1'b1) begin
            buf_a_we    = 1'b1;
            buf_a_waddr = {2'd0, pool_out_addr[9:0]};
            buf_a_wdata = next_pool_max;
        end else if (state == S_FC_POST && layer_id == 3'd3) begin
            buf_a_we    = 1'b1;
            buf_a_waddr = {7'd0, co[4:0]};
            buf_a_wdata = relu_sat;
        end
    end

    wire buf_b_we = (state == S_CONV_POST) && (sub == 2'd3) && (in_buf_sel == 1'b0);

    always @(posedge clk) begin
        if (buf_a_we)
            buf_a[buf_a_waddr] <= buf_a_wdata;
        if (buf_b_we)
            buf_b[pool_out_addr[10:0]] <= next_pool_max;
    end

    // =========================================================================
    // 5. SEKUENSIAL UTAMA (FSM + 3-STAGE PIPELINED MAC DENGAN ZERO-SKIPPING)
    // =========================================================================
    always @(posedge clk) begin
        if (rst) begin
            state         <= S_IDLE;
            done          <= 1'b0;
            pred_class    <= 2'd0;
            logit0        <= 8'sd0;
            logit1        <= 8'sd0;
            logit2        <= 8'sd0;
            logit3        <= 8'sd0;
            cycle_count   <= 32'd0;
            layer_id      <= 3'd0;
            pipe_valid    <= 1'b0;
            pipe_valid_d2 <= 1'b0;
            is_pad_d1     <= 1'b0;
            in_buf_sel_d1 <= 1'b0;
            layer_id_d1   <= 3'd0;
            act_d2        <= 8'sd0;
            w_d2          <= 8'sd0;
        end else begin
            if (state != S_IDLE) begin
                cycle_count <= cycle_count + 32'd1;
            end

            case (state)
                S_IDLE: begin
                    if (start) begin
                        done        <= 1'b0;
                        cycle_count <= 32'd0;
                        layer_id    <= 3'd0;
                        state       <= S_LAYER_SETUP;
                    end
                end

                S_LAYER_SETUP: begin
                    co        <= 6'd0;
                    pr        <= 5'd0;
                    pc        <= 5'd0;
                    sub       <= 2'd0;
                    co_w_base <= 14'd0;
                    case (layer_id)
                        3'd0: begin // Conv1: 3x32x32 -> 8x16x16, right_shift=8
                            is_conv <= 1'b1; in_buf_sel <= 1'b0;
                            cin_cfg <= 9'd3; cout_cfg <= 6'd8;
                            in_h_cfg <= 6'd32; in_w_cfg <= 6'd32;
                            pool_h_cfg <= 5'd16; pool_w_cfg <= 5'd16;
                            shift_cfg <= 4'd8; filter_w_stride <= 14'd27;
                            state <= S_INIT_PIXEL;
                        end
                        3'd1: begin // Conv2: 8x16x16 -> 16x8x8, right_shift=8
                            is_conv <= 1'b1; in_buf_sel <= 1'b1;
                            cin_cfg <= 9'd8; cout_cfg <= 6'd16;
                            in_h_cfg <= 6'd16; in_w_cfg <= 6'd16;
                            pool_h_cfg <= 5'd8; pool_w_cfg <= 5'd8;
                            shift_cfg <= 4'd8; filter_w_stride <= 14'd72;
                            state <= S_INIT_PIXEL;
                        end
                        3'd2: begin // Conv3: 16x8x8 -> 24x4x4, right_shift=7
                            is_conv <= 1'b1; in_buf_sel <= 1'b0;
                            cin_cfg <= 9'd16; cout_cfg <= 6'd24;
                            in_h_cfg <= 6'd8; in_w_cfg <= 6'd8;
                            pool_h_cfg <= 5'd4; pool_w_cfg <= 5'd4;
                            shift_cfg <= 4'd7; filter_w_stride <= 14'd144;
                            state <= S_INIT_PIXEL;
                        end
                        3'd3: begin // FC1: 384 -> 32, right_shift=8
                            is_conv <= 1'b0; in_buf_sel <= 1'b1;
                            cin_cfg <= 9'd384; cout_cfg <= 6'd32;
                            shift_cfg <= 4'd8; filter_w_stride <= 14'd384;
                            state <= S_FC_INIT;
                        end
                        default: begin // FC2: 32 -> 4, right_shift=8
                            is_conv <= 1'b0; in_buf_sel <= 1'b0;
                            cin_cfg <= 9'd32; cout_cfg <= 6'd4;
                            shift_cfg <= 4'd8; filter_w_stride <= 14'd32;
                            state <= S_FC_INIT;
                        end
                    endcase
                end

                // --------------------- KONVOLUSI + RELU + POOL ---------------------
                S_INIT_PIXEL: begin
                    acc           <= cur_bias;
                    w_ptr         <= co_w_base;
                    ci            <= 9'd0;
                    kh            <= 2'd0;
                    kw            <= 2'd0;
                    pipe_valid    <= 1'b0;
                    pipe_valid_d2 <= 1'b0;
                    if (sub == 2'd0)
                        pool_max <= 8'sd0;
                    state <= S_CONV_RUN;
                end

                S_CONV_RUN: begin
                    is_pad_d1     <= is_pad;
                    in_buf_sel_d1 <= in_buf_sel;
                    layer_id_d1   <= layer_id;
                    pipe_valid    <= 1'b1;
                    w_ptr         <= w_ptr + 14'd1;

                    act_d2        <= cur_act;
                    w_d2          <= cur_w;
                    pipe_valid_d2 <= pipe_valid;

                    if (pipe_valid_d2 && (act_d2 != 8'sd0) && (w_d2 != 8'sd0)) begin
                        acc <= acc + ($signed(act_d2) * $signed(w_d2));
                    end

                    if ((ci == cin_cfg - 9'd1) && (kh == 2'd2) && (kw == 2'd2)) begin
                        state <= S_CONV_DRAIN;
                    end else if (kw == 2'd2) begin
                        kw <= 2'd0;
                        if (kh == 2'd2) begin
                            kh <= 2'd0;
                            ci <= ci + 9'd1;
                        end else begin
                            kh <= kh + 2'd1;
                        end
                    end else begin
                        kw <= kw + 2'd1;
                    end
                end

                S_CONV_DRAIN: begin
                    act_d2        <= cur_act;
                    w_d2          <= cur_w;
                    pipe_valid_d2 <= pipe_valid;
                    pipe_valid    <= 1'b0;

                    if (pipe_valid_d2 && (act_d2 != 8'sd0) && (w_d2 != 8'sd0)) begin
                        acc <= acc + ($signed(act_d2) * $signed(w_d2));
                    end
                    state <= S_CONV_DRAIN2;
                end

                S_CONV_DRAIN2: begin
                    if (pipe_valid_d2 && (act_d2 != 8'sd0) && (w_d2 != 8'sd0)) begin
                        acc <= acc + ($signed(act_d2) * $signed(w_d2));
                    end
                    pipe_valid_d2 <= 1'b0;
                    state         <= S_CONV_POST;
                end

                S_CONV_POST: begin
                    pool_max <= next_pool_max;
                    if (sub == 2'd3) begin
                        sub <= 2'd0;
                        if ((co == cout_cfg - 6'd1) && (pr == pool_h_cfg - 5'd1) && (pc == pool_w_cfg - 5'd1)) begin
                            layer_id <= layer_id + 3'd1;
                            state    <= S_LAYER_SETUP;
                        end else begin
                            if (pc == pool_w_cfg - 5'd1) begin
                                pc <= 5'd0;
                                if (pr == pool_h_cfg - 5'd1) begin
                                    pr        <= 5'd0;
                                    co        <= co + 6'd1;
                                    co_w_base <= co_w_base + filter_w_stride;
                                end else begin
                                    pr <= pr + 5'd1;
                                end
                            end else begin
                                pc <= pc + 5'd1;
                            end
                            state <= S_INIT_PIXEL;
                        end
                    end else begin
                        sub   <= sub + 2'd1;
                        state <= S_INIT_PIXEL;
                    end
                end

                // ------------------------ FULLY CONNECTED ------------------------
                S_FC_INIT: begin
                    acc           <= cur_bias;
                    w_ptr         <= co_w_base;
                    ci            <= 9'd0;
                    pipe_valid    <= 1'b0;
                    pipe_valid_d2 <= 1'b0;
                    is_pad_d1     <= 1'b0;
                    state         <= S_FC_RUN;
                end

                S_FC_RUN: begin
                    is_pad_d1     <= 1'b0;
                    in_buf_sel_d1 <= in_buf_sel;
                    layer_id_d1   <= layer_id;
                    pipe_valid    <= 1'b1;
                    w_ptr         <= w_ptr + 14'd1;

                    act_d2        <= cur_act;
                    w_d2          <= cur_w;
                    pipe_valid_d2 <= pipe_valid;

                    if (pipe_valid_d2 && (act_d2 != 8'sd0) && (w_d2 != 8'sd0)) begin
                        acc <= acc + ($signed(act_d2) * $signed(w_d2));
                    end

                    if (ci == cin_cfg - 9'd1) begin
                        state <= S_FC_DRAIN;
                    end else begin
                        ci <= ci + 9'd1;
                    end
                end

                S_FC_DRAIN: begin
                    act_d2        <= cur_act;
                    w_d2          <= cur_w;
                    pipe_valid_d2 <= pipe_valid;
                    pipe_valid    <= 1'b0;

                    if (pipe_valid_d2 && (act_d2 != 8'sd0) && (w_d2 != 8'sd0)) begin
                        acc <= acc + ($signed(act_d2) * $signed(w_d2));
                    end
                    state <= S_FC_DRAIN2;
                end

                S_FC_DRAIN2: begin
                    if (pipe_valid_d2 && (act_d2 != 8'sd0) && (w_d2 != 8'sd0)) begin
                        acc <= acc + ($signed(act_d2) * $signed(w_d2));
                    end
                    pipe_valid_d2 <= 1'b0;
                    state         <= S_FC_POST;
                end

                S_FC_POST: begin
                    if (layer_id != 3'd3) begin
                        case (co[1:0])
                            2'd0: logit0 <= linear_sat;
                            2'd1: logit1 <= linear_sat;
                            2'd2: logit2 <= linear_sat;
                            2'd3: logit3 <= linear_sat;
                        endcase
                    end

                    if (co == cout_cfg - 6'd1) begin
                        if (layer_id == 3'd3) begin
                            layer_id <= 3'd4;
                            state    <= S_LAYER_SETUP;
                        end else begin
                            state <= S_ARGMAX;
                        end
                    end else begin
                        co        <= co + 6'd1;
                        co_w_base <= co_w_base + filter_w_stride;
                        state     <= S_FC_INIT;
                    end
                end

                // ---------------------------- ARGMAX -----------------------------
                S_ARGMAX: begin
                    if ((logit0 >= logit1) && (logit0 >= logit2) && (logit0 >= logit3))
                        pred_class <= 2'd0;
                    else if ((logit1 >= logit0) && (logit1 >= logit2) && (logit1 >= logit3))
                        pred_class <= 2'd1;
                    else if ((logit2 >= logit0) && (logit2 >= logit1) && (logit2 >= logit3))
                        pred_class <= 2'd2;
                    else
                        pred_class <= 2'd3;

                    done  <= 1'b1;
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule