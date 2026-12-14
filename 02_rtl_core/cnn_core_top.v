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
    // 1. MEMORI BOBOT & BIAS (BRAM / ROM TERKUANTISASI INT8 & INT32)
    // =========================================================================
    reg signed [7:0]  w1_mem [0:215];    // 8 x 3 x 3 x 3
    reg signed [31:0] b1_mem [0:7];
    reg signed [7:0]  w2_mem [0:1151];   // 16 x 8 x 3 x 3
    reg signed [31:0] b2_mem [0:15];
    reg signed [7:0]  w3_mem [0:3455];   // 24 x 16 x 3 x 3
    reg signed [31:0] b3_mem [0:23];
    reg signed [7:0]  w4_mem [0:12287];  // 32 x 384
    reg signed [31:0] b4_mem [0:31];
    reg signed [7:0]  w5_mem [0:127];    // 4 x 32
    reg signed [31:0] b5_mem [0:3];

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
    // 2. PING-PONG FEATURE MAP BUFFER (HEMAT BRAM)
    // =========================================================================
    reg signed [7:0] buf_a [0:3071]; // Input (3072) -> Pool2 (1024) -> FC1 (32)
    reg signed [7:0] buf_b [0:2047]; // Pool1 (2048) -> Pool3 (384)

    // =========================================================================
    // 3. STATE MACHINE & REGISTER KONTROL LAYER
    // =========================================================================
    localparam S_IDLE        = 4'd0,
               S_LAYER_SETUP = 4'd1,
               S_INIT_PIXEL  = 4'd2,
               S_CONV_RUN    = 4'd3,
               S_CONV_DRAIN  = 4'd4,
               S_CONV_POST   = 4'd5,
               S_FC_INIT     = 4'd6,
               S_FC_RUN      = 4'd7,
               S_FC_DRAIN    = 4'd8,
               S_FC_POST     = 4'd9,
               S_ARGMAX      = 4'd10;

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

    // Pencacah iterasi
    reg [5:0]  co;
    reg [4:0]  pr, pc;
    reg [1:0]  sub;
    reg [8:0]  ci;
    reg [1:0]  kh, kw;

    // Register Pipeline MAC & Akumulator
    reg signed [31:0] acc;
    reg signed [7:0]  act_reg;
    reg signed [7:0]  w_reg;
    reg               pipe_valid;
    reg signed [7:0]  pool_max;

    // =========================================================================
    // 4. LOGIKA KOMBINASIONAL PENGALAMATAN & SELEKSI BOBOT
    // =========================================================================
    wire signed [6:0] coord_r = $signed({1'b0, pr, sub[1]}) + $signed({5'd0, kh}) - 7'sd1;
    wire signed [6:0] coord_c = $signed({1'b0, pc, sub[0]}) + $signed({5'd0, kw}) - 7'sd1;
    wire is_pad = (coord_r < 7'sd0) || (coord_r >= $signed({1'b0, in_h_cfg})) ||
                  (coord_c < 7'sd0) || (coord_c >= $signed({1'b0, in_w_cfg}));

    wire [11:0] conv_in_addr  = ({3'd0, ci} * {6'd0, in_h_cfg} + {6'd0, coord_r[5:0]}) * {6'd0, in_w_cfg} + {6'd0, coord_c[5:0]};
    wire [13:0] conv_w_addr   = (({8'd0, co} * {5'd0, cin_cfg} + {5'd0, ci}) * 14'd3 + {12'd0, kh}) * 14'd3 + {12'd0, kw};
    wire [13:0] fc_w_addr     = ({8'd0, co} * {5'd0, cin_cfg}) + {5'd0, ci};
    wire [13:0] active_w_addr = is_conv ? conv_w_addr : fc_w_addr;

    reg signed [7:0]  cur_weight;
    reg signed [31:0] cur_bias;

    always @(*) begin
        case (layer_id)
            3'd0: begin
                cur_weight = w1_mem[active_w_addr[7:0]];
                cur_bias   = b1_mem[co[2:0]];
            end
            3'd1: begin
                cur_weight = w2_mem[active_w_addr[10:0]];
                cur_bias   = b2_mem[co[3:0]];
            end
            3'd2: begin
                cur_weight = w3_mem[active_w_addr[11:0]];
                cur_bias   = b3_mem[co[4:0]];
            end
            3'd3: begin
                cur_weight = w4_mem[active_w_addr[13:0]];
                cur_bias   = b4_mem[co[4:0]];
            end
            default: begin
                cur_weight = w5_mem[active_w_addr[6:0]];
                cur_bias   = b5_mem[co[1:0]];
            end
        endcase
    end

    // Hasil shift dan aktivasi
    wire signed [31:0] shifted_acc = acc >>> shift_cfg;
    wire signed [7:0]  relu_sat    = (shifted_acc < 32'sd0)   ? 8'sd0 :
                                     (shifted_acc > 32'sd127) ? 8'sd127 : shifted_acc[7:0];
    wire signed [7:0]  linear_sat  = (shifted_acc < -32'sd128) ? -8'sd128 :
                                     (shifted_acc >  32'sd127) ?  8'sd127 : shifted_acc[7:0];

    wire signed [7:0]  next_pool_max = (sub == 2'd0 || relu_sat > pool_max) ? relu_sat : pool_max;
    wire [11:0]        pool_out_addr = ({6'd0, co} * {7'd0, pool_h_cfg} + {7'd0, pr}) * {7'd0, pool_w_cfg} + {7'd0, pc};

    // =========================================================================
    // 5. SEKUENSIAL UTAMA (FSM + PIPELINED MAC DENGAN ZERO-SKIPPING)
    // =========================================================================
    always @(posedge clk) begin
        if (rst) begin
            state       <= S_IDLE;
            done        <= 1'b0;
            pred_class  <= 2'd0;
            logit0      <= 8'sd0;
            logit1      <= 8'sd0;
            logit2      <= 8'sd0;
            logit3      <= 8'sd0;
            cycle_count <= 32'd0;
            layer_id    <= 3'd0;
            pipe_valid  <= 1'b0;
        end else begin
            // Tulis piksel input saat IDLE
            if (state == S_IDLE && in_we) begin
                buf_a[in_addr] <= in_data;
            end

            // Pencacah siklus aktif selama inferensi berjalan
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
                    co  <= 6'd0;
                    pr  <= 5'd0;
                    pc  <= 5'd0;
                    sub <= 2'd0;
                    case (layer_id)
                        3'd0: begin // Conv1: 3x32x32 -> 8x16x16, right_shift=8
                            is_conv <= 1'b1; in_buf_sel <= 1'b0;
                            cin_cfg <= 9'd3; cout_cfg <= 6'd8;
                            in_h_cfg <= 6'd32; in_w_cfg <= 6'd32;
                            pool_h_cfg <= 5'd16; pool_w_cfg <= 5'd16;
                            shift_cfg <= 4'd8;
                            state <= S_INIT_PIXEL;
                        end
                        3'd1: begin // Conv2: 8x16x16 -> 16x8x8, right_shift=8
                            is_conv <= 1'b1; in_buf_sel <= 1'b1;
                            cin_cfg <= 9'd8; cout_cfg <= 6'd16;
                            in_h_cfg <= 6'd16; in_w_cfg <= 6'd16;
                            pool_h_cfg <= 5'd8; pool_w_cfg <= 5'd8;
                            shift_cfg <= 4'd8;
                            state <= S_INIT_PIXEL;
                        end
                        3'd2: begin // Conv3: 16x8x8 -> 24x4x4, right_shift=7
                            is_conv <= 1'b1; in_buf_sel <= 1'b0;
                            cin_cfg <= 9'd16; cout_cfg <= 6'd24;
                            in_h_cfg <= 6'd8; in_w_cfg <= 6'd8;
                            pool_h_cfg <= 5'd4; pool_w_cfg <= 5'd4;
                            shift_cfg <= 4'd7;
                            state <= S_INIT_PIXEL;
                        end
                        3'd3: begin // FC1: 384 -> 32, right_shift=8
                            is_conv <= 1'b0; in_buf_sel <= 1'b1;
                            cin_cfg <= 9'd384; cout_cfg <= 6'd32;
                            shift_cfg <= 4'd8;
                            state <= S_FC_INIT;
                        end
                        default: begin // FC2: 32 -> 4, right_shift=8
                            is_conv <= 1'b0; in_buf_sel <= 1'b0;
                            cin_cfg <= 9'd32; cout_cfg <= 6'd4;
                            shift_cfg <= 4'd8;
                            state <= S_FC_INIT;
                        end
                    endcase
                end

                // --------------------- KONVOLUSI + RELU + POOL ---------------------
                S_INIT_PIXEL: begin
                    acc        <= cur_bias;
                    ci         <= 9'd0;
                    kh         <= 2'd0;
                    kw         <= 2'd0;
                    pipe_valid <= 1'b0;
                    if (sub == 2'd0)
                        pool_max <= 8'sd0;
                    state <= S_CONV_RUN;
                end

                S_CONV_RUN: begin
                    // Tahap 1 Pipeline: Ambil aktivasi & bobot
                    act_reg    <= is_pad ? 8'sd0 : (in_buf_sel ? buf_b[conv_in_addr] : buf_a[conv_in_addr]);
                    w_reg      <= cur_weight;
                    pipe_valid <= 1'b1;

                    // Tahap 2 Pipeline: MAC dengan Zero-Skipping
                    if (pipe_valid && (act_reg != 8'sd0) && (w_reg != 8'sd0)) begin
                        acc <= acc + ($signed(act_reg) * $signed(w_reg));
                    end

                    // Kontrol iterasi kernel (ci, kh, kw)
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
                    if ((act_reg != 8'sd0) && (w_reg != 8'sd0)) begin
                        acc <= acc + ($signed(act_reg) * $signed(w_reg));
                    end
                    pipe_valid <= 1'b0;
                    state      <= S_CONV_POST;
                end

                S_CONV_POST: begin
                    pool_max <= next_pool_max;
                    if (sub == 2'd3) begin
                        if (in_buf_sel == 1'b0)
                            buf_b[pool_out_addr] <= next_pool_max;
                        else
                            buf_a[pool_out_addr[9:0]] <= next_pool_max;

                        sub <= 2'd0;
                        if ((co == cout_cfg - 6'd1) && (pr == pool_h_cfg - 5'd1) && (pc == pool_w_cfg - 5'd1)) begin
                            layer_id <= layer_id + 3'd1;
                            state    <= S_LAYER_SETUP;
                        end else begin
                            if (pc == pool_w_cfg - 5'd1) begin
                                pc <= 5'd0;
                                if (pr == pool_h_cfg - 5'd1) begin
                                    pr <= 5'd0;
                                    co <= co + 6'd1;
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
                    acc        <= cur_bias;
                    ci         <= 9'd0;
                    pipe_valid <= 1'b0;
                    state      <= S_FC_RUN;
                end

                S_FC_RUN: begin
                    act_reg    <= in_buf_sel ? buf_b[ci[10:0]] : buf_a[ci[11:0]];
                    w_reg      <= cur_weight;
                    pipe_valid <= 1'b1;

                    if (pipe_valid && (act_reg != 8'sd0) && (w_reg != 8'sd0)) begin
                        acc <= acc + ($signed(act_reg) * $signed(w_reg));
                    end

                    if (ci == cin_cfg - 9'd1) begin
                        state <= S_FC_DRAIN;
                    end else begin
                        ci <= ci + 9'd1;
                    end
                end

                S_FC_DRAIN: begin
                    if ((act_reg != 8'sd0) && (w_reg != 8'sd0)) begin
                        acc <= acc + ($signed(act_reg) * $signed(w_reg));
                    end
                    pipe_valid <= 1'b0;
                    state      <= S_FC_POST;
                end

                S_FC_POST: begin
                    if (layer_id == 3'd3) begin
                        buf_a[co[4:0]] <= relu_sat;
                    end else begin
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
                        co    <= co + 6'd1;
                        state <= S_FC_INIT;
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