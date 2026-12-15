`timescale 1ns / 1ps

module tb_basys3_system;

    localparam real CLK_PERIOD = 10.0;        // 100 MHz
    localparam real BIT_PERIOD = 8680.0;      // 115200 bps (868 siklus @ 100 MHz)

    reg         clk;
    reg         btnC;
    reg  [2:0]  sw;
    reg         RsRx;
    wire        RsTx;
    wire [6:0]  seg;
    wire [3:0]  an;
    wire [15:0] led;

    reg [7:0] img_mem [0:3071];
    reg [7:0] rx_packet [0:15];
    integer   rx_count;
    integer   i;

    basys3_system_top dut (
        .clk  (clk),
        .btnC (btnC),
        .sw   (sw),
        .RsRx (RsRx),
        .RsTx (RsTx),
        .seg  (seg),
        .an   (an),
        .led  (led)
    );

    // Clock 100 MHz
    initial clk = 1'b0;
    always #(CLK_PERIOD / 2.0) clk = ~clk;

    // Task kirim 1 byte lewat jalur serial UART RX (8N1, LSB-first)
    task uart_send_byte(input [7:0] data);
        integer b;
        begin
            RsRx = 1'b0; // Start bit
            #(BIT_PERIOD);
            for (b = 0; b < 8; b = b + 1) begin
                RsRx = data[b];
                #(BIT_PERIOD);
            end
            RsRx = 1'b1; // Stop bit
            #(BIT_PERIOD);
        end
    endtask

    // Monitor penangkap data serial yang dikirim balik oleh Basys 3 (RsTx)
    initial begin
        rx_count = 0;
        forever begin
            @(negedge RsTx); // Tunggu start bit dari Basys 3
            #(BIT_PERIOD + (BIT_PERIOD / 2.0));
            for (i = 0; i < 8; i = i + 1) begin
                rx_packet[rx_count][i] = RsTx;
                #(BIT_PERIOD);
            end
            $display("[UART TX] Byte #%0d diterima = 0x%02h (%0d)",
                     rx_count, rx_packet[rx_count], $signed(rx_packet[rx_count]));
            rx_count = rx_count + 1;
        end
    end

    // Skenario uji utama
    initial begin
        btnC = 1'b1;
        sw   = 3'b000;
        RsRx = 1'b1;
        $readmemh("C:/Users/A S U S/LSI/01_python_model/exported_hw_files/test_img_0.mem", img_mem);

        #200;
        btnC = 1'b0;
        #500;

        $display("=== MULAI SIMULASI SISTEM BASYS 3 (UART 115200 bps) ===");
        $display("Mengirim header 0xAA + 3072 byte test_img_0.mem (uint8)...");

        uart_send_byte(8'hAA);
        for (i = 0; i < 3072; i = i + 1) begin
            uart_send_byte(img_mem[i] ^ 8'h80); // int8 -> uint8 untuk protokol UART
        end

        $display("Pengiriman gambar selesai. Menunggu hasil inferensi CNN & balasan UART...");

        // Tunggu inferensi (~7.91 ms) + transmisi 6 byte respons (~0.6 ms)
        #12_000_000;

        $display("=== HASIL AKHIR BASYS 3 ===");
        $display("Total byte respons UART : %0d (Header = 0x%02h, Prediksi Kelas = %0d)",
                 rx_count, rx_packet[0], rx_packet[1]);
        $display("Status LED[15:0]        : %b (One-hot LED[15:12] = %b)", led, led[15:12]);
        $display("7-Segment (an / seg)    : an=%b | seg=%b", an, seg);

        if (rx_count == 6 && rx_packet[0] == 8'h55 && rx_packet[1] == 8'd0)
            $display("STATUS: PASS (Cocok 100%% dengan kelas target = 0 / Cat)");
        else
            $display("STATUS: PERIKSA PAKET RESPONS");

        $finish;
    end

endmodule