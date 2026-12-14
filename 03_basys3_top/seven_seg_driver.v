`timescale 1ns / 1ps

module seven_seg_driver (
    input  wire       clk,        // 100 MHz
    input  wire       rst,
    input  wire       has_result, // 0: tampilkan "----", 1: tampilkan nama kelas
    input  wire [1:0] pred_class, // 0=cat, 1=deer, 2=dog, 3=horse
    output reg  [6:0] seg,        // {CG, CF, CE, CD, CC, CB, CA} aktif LOW
    output reg  [3:0] an          // Anode digit [3:0] aktif LOW
);

    // Refresh rate ~1 kHz (100 MHz / 2^17)
    reg [16:0] refresh_cnt;
    always @(posedge clk) begin
        if (rst)
            refresh_cnt <= 17'd0;
        else
            refresh_cnt <= refresh_cnt + 17'd1;
    end

    wire [1:0] active_digit = refresh_cnt[16:15];

    // Kode segmen aktif LOW: {CG, CF, CE, CD, CC, CB, CA}
    localparam CHAR_BLANK = 7'b1111111,
               CHAR_DASH  = 7'b0111111,
               CHAR_C     = 7'b1000110,
               CHAR_A     = 7'b0001000,
               CHAR_t     = 7'b0000111,
               CHAR_d     = 7'b0100001,
               CHAR_E     = 7'b0000110,
               CHAR_r     = 7'b0101111,
               CHAR_o     = 7'b0100011,
               CHAR_G     = 7'b1000010,
               CHAR_H     = 7'b0001001,
               CHAR_S     = 7'b0010010;

    reg [6:0] char3, char2, char1, char0; // char3 = digit paling kiri

    always @(*) begin
        if (!has_result) begin
            char3 = CHAR_DASH;
            char2 = CHAR_DASH;
            char1 = CHAR_DASH;
            char0 = CHAR_DASH;
        end else begin
            case (pred_class)
                2'd0: begin // "CAt "
                    char3 = CHAR_C;
                    char2 = CHAR_A;
                    char1 = CHAR_t;
                    char0 = CHAR_BLANK;
                end
                2'd1: begin // "dEEr"
                    char3 = CHAR_d;
                    char2 = CHAR_E;
                    char1 = CHAR_E;
                    char0 = CHAR_r;
                end
                2'd2: begin // "doG "
                    char3 = CHAR_d;
                    char2 = CHAR_o;
                    char1 = CHAR_G;
                    char0 = CHAR_BLANK;
                end
                default: begin // "HorS"
                    char3 = CHAR_H;
                    char2 = CHAR_o;
                    char1 = CHAR_r;
                    char0 = CHAR_S;
                end
            endcase
        end
    end

    always @(*) begin
        case (active_digit)
            2'd0: begin an = 4'b1110; seg = char0; end // Paling kanan
            2'd1: begin an = 4'b1101; seg = char1; end
            2'd2: begin an = 4'b1011; seg = char2; end
            2'd3: begin an = 4'b0111; seg = char3; end // Paling kiri
        endcase
    end

endmodule