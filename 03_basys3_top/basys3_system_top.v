`timescale 1ns / 1ps

module basys3_system_top #(
    parameter MEM_PATH = ""
)(
    input  wire        clk,        // 100 MHz on-board oscillator (W5)
    input  wire        btnC,       // Center button -> Reset / Resync (U18)
    input  wire [2:0]  sw,         // Switch SW2..SW0 untuk inspeksi debug di LED
    input  wire        RsRx,       // USB-UART RX dari PC (B18)
    output wire        RsTx,       // USB-UART TX ke PC (A18)
    output wire [6:0]  seg,        // 7-Segment cathodes
    output wire [3:0]  an,         // 7-Segment anodes
    output reg  [15:0] led         // 16 LED indikator status & hasil
);

    wire rst = btnC;

    // =========================================================================
    // 1. INSTANSIASI UART RX & TX (115200 bps @ 100 MHz -> 868 clk/bit)
    // =========================================================================
    wire       rx_valid;
    wire [7:0] rx_data;

    uart_rx #(
        .CLKS_PER_BIT(868)
    ) u_uart_rx (
        .clk     (clk),
        .rst     (rst),
        .rx      (RsRx),
        .rx_valid(rx_valid),
        .rx_data (rx_data)
    );

    reg        tx_start;
    reg  [7:0] tx_data;
    wire       tx_busy;

    uart_tx #(
        .CLKS_PER_BIT(868)
    ) u_uart_tx (
        .clk     (clk),
        .rst     (rst),
        .tx_start(tx_start),
        .tx_data (tx_data),
        .tx      (RsTx),
        .tx_busy (tx_busy)
    );

    // =========================================================================
    // 2. INSTANSIASI INTI AKSELERATOR CNN (cnn_core_top)
    // =========================================================================
    reg               core_in_we;
    reg  [11:0]       core_in_addr;
    reg  signed [7:0] core_in_data;
    reg               core_start;

    wire              core_done;
    wire [1:0]        core_pred;
    wire signed [7:0] core_logit0;
    wire signed [7:0] core_logit1;
    wire signed [7:0] core_logit2;
    wire signed [7:0] core_logit3;
    wire [31:0]       core_cycles;

    cnn_core_top #(
        .MEM_PATH(MEM_PATH)
    ) u_cnn_core (
        .clk        (clk),
        .rst        (rst),
        .in_we      (core_in_we),
        .in_addr    (core_in_addr),
        .in_data    (core_in_data),
        .start      (core_start),
        .done       (core_done),
        .pred_class (core_pred),
        .logit0     (core_logit0),
        .logit1     (core_logit1),
        .logit2     (core_logit2),
        .logit3     (core_logit3),
        .cycle_count(core_cycles)
    );

    // =========================================================================
    // 3. KONTROL PROTOKOL SERIAL PC <-> BASYS 3
    //    RX Frame : [0xAA] + [3072 byte piksel uint8]
    //    TX Frame : [0x55] + [1 byte pred_class] + [4 byte cycle_count MSB..LSB]
    // =========================================================================
    localparam S_WAIT_HEADER   = 3'd0,
               S_RECV_PIXELS   = 3'd1,
               S_START_CORE    = 3'd2,
               S_WAIT_INFER    = 3'd3,
               S_TX_LOAD       = 3'd4,
               S_TX_WAIT_START = 3'd5,
               S_TX_WAIT_DONE  = 3'd6;

    reg [2:0]  sys_state;
    reg [11:0] pix_cnt;
    reg [2:0]  tx_idx;
    reg        has_result;
    reg [1:0]  latched_pred;
    reg [31:0] latched_cycles;

    always @(posedge clk) begin
        if (rst) begin
            sys_state      <= S_WAIT_HEADER;
            pix_cnt        <= 12'd0;
            tx_idx         <= 3'd0;
            core_in_we     <= 1'b0;
            core_in_addr   <= 12'd0;
            core_in_data   <= 8'sd0;
            core_start     <= 1'b0;
            tx_start       <= 1'b0;
            tx_data        <= 8'd0;
            has_result     <= 1'b0;
            latched_pred   <= 2'd0;
            latched_cycles <= 32'd0;
        end else begin
            core_in_we <= 1'b0;
            core_start <= 1'b0;
            tx_start   <= 1'b0;

            case (sys_state)
                // Tunggu byte header 0xAA dari PC
                S_WAIT_HEADER: begin
                    if (rx_valid && (rx_data == 8'hAA)) begin
                        pix_cnt   <= 12'd0;
                        sys_state <= S_RECV_PIXELS;
                    end
                end

                // Terima 3072 byte piksel dan konversi uint8 [0..255] -> int8 [-128..127]
                S_RECV_PIXELS: begin
                    if (rx_valid) begin
                        core_in_we   <= 1'b1;
                        core_in_addr <= pix_cnt;
                        core_in_data <= {~rx_data[7], rx_data[6:0]}; // rx_data ^ 8'h80

                        if (pix_cnt == 12'd3071) begin
                            sys_state <= S_START_CORE;
                        end else begin
                            pix_cnt <= pix_cnt + 12'd1;
                        end
                    end
                end

                // Picu inferensi CNN 1 siklus clock
                S_START_CORE: begin
                    core_start <= 1'b1;
                    sys_state  <= S_WAIT_INFER;
                end

                // Tunggu hingga CNN selesai menghitung
                S_WAIT_INFER: begin
                    if (core_done) begin
                        has_result     <= 1'b1;
                        latched_pred   <= core_pred;
                        latched_cycles <= core_cycles;
                        tx_idx         <= 3'd0;
                        sys_state      <= S_TX_LOAD;
                    end
                end

                // Kirim 6 byte hasil kembali ke PC via UART TX
                S_TX_LOAD: begin
                    case (tx_idx)
                        3'd0: tx_data <= 8'h55;
                        3'd1: tx_data <= {6'd0, latched_pred};
                        3'd2: tx_data <= latched_cycles[31:24];
                        3'd3: tx_data <= latched_cycles[23:16];
                        3'd4: tx_data <= latched_cycles[15:8];
                        default: tx_data <= latched_cycles[7:0];
                    endcase
                    tx_start  <= 1'b1;
                    sys_state <= S_TX_WAIT_START;
                end

                S_TX_WAIT_START: begin
                    if (tx_busy)
                        sys_state <= S_TX_WAIT_DONE;
                end

                S_TX_WAIT_DONE: begin
                    if (!tx_busy) begin
                        if (tx_idx == 3'd5) begin
                            sys_state <= S_WAIT_HEADER;
                        end else begin
                            tx_idx    <= tx_idx + 3'd1;
                            sys_state <= S_TX_LOAD;
                        end
                    end
                end

                default: sys_state <= S_WAIT_HEADER;
            endcase
        end
    end

    // =========================================================================
    // 4. DRIVER 7-SEGMENT DISPLAY & LED INDIKATOR BASYS 3
    // =========================================================================
    seven_seg_driver u_seven_seg (
        .clk       (clk),
        .rst       (rst),
        .has_result(has_result),
        .pred_class(latched_pred),
        .seg       (seg),
        .an        (an)
    );

    always @(*) begin
        // LED[15:12]: One-hot kelas prediksi (LD12=cat, LD13=deer, LD14=dog, LD15=horse)
        led[15:12] = has_result ? (4'b0001 << latched_pred) : 4'b0000;
        // LED[11:9]: Status FSM sistem
        led[11:9]  = sys_state;
        // LED[8]: Indikator selesai minimal 1 inferensi
        led[8]     = has_result;
        // LED[7:0]: Debug nilai logit atau byte cycle_count via SW[2:0]
        if (sw[2]) begin
            led[7:0] = latched_cycles[15:8];
        end else begin
            case (sw[1:0])
                2'd0: led[7:0] = core_logit0;
                2'd1: led[7:0] = core_logit1;
                2'd2: led[7:0] = core_logit2;
                2'd3: led[7:0] = core_logit3;
            endcase
        end
    end

endmodule