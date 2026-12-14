`timescale 1ns / 1ps

module tb_cnn_core;

    // Path absolut ke folder hasil ekspor Python (menggunakan forward slash '/')
    localparam string BASE_MEM_PATH = "C:/Users/A S U S/LSI/01_python_model/exported_hw_files/";

    reg               clk;
    reg               rst;
    reg               in_we;
    reg  [11:0]       in_addr;
    reg  signed [7:0] in_data;
    reg               start;

    wire              done;
    wire [1:0]        pred_class;
    wire signed [7:0] logit0;
    wire signed [7:0] logit1;
    wire signed [7:0] logit2;
    wire signed [7:0] logit3;
    wire [31:0]       cycle_count;

    // Memori sementara untuk memuat gambar uji (3 x 32 x 32 = 3072 byte)
    reg signed [7:0] img_mem [0:3071];

    // Instansiasi modul inti CNN
    cnn_core_top #(
        .MEM_PATH(BASE_MEM_PATH)
    ) dut (
        .clk        (clk),
        .rst        (rst),
        .in_we      (in_we),
        .in_addr    (in_addr),
        .in_data    (in_data),
        .start      (start),
        .done       (done),
        .pred_class (pred_class),
        .logit0     (logit0),
        .logit1     (logit1),
        .logit2     (logit2),
        .logit3     (logit3),
        .cycle_count(cycle_count)
    );

    // Pembangkit clock 100 MHz (periode 10 ns)
    initial clk = 1'b0;
    always #5 clk = ~clk;

    // Task untuk memuat 1 gambar .mem dan menjalankan inferensi
    task run_single_image(input integer img_idx, input string img_file);
        integer i;
        begin
            $readmemh({BASE_MEM_PATH, img_file}, img_mem);

            // Tulis 3072 piksel ke buffer input FPGA
            for (i = 0; i < 3072; i = i + 1) begin
                @(negedge clk);
                in_we   = 1'b1;
                in_addr = i[11:0];
                in_data = img_mem[i];
            end
            @(negedge clk);
            in_we = 1'b0;

            // Picu sinyal start selama 1 siklus clock
            @(negedge clk);
            start = 1'b1;
            @(posedge clk);
            @(negedge clk);
            start = 1'b0;

            // Tunggu hingga inferensi selesai
            wait (done == 1'b1);
            @(posedge clk);

            $display("Img %0d | Pred=%0d | Logits=[%0d, %0d, %0d, %0d] | Cycles=%0d (%.3f ms @100MHz)",
                     img_idx, pred_class, logit0, logit1, logit2, logit3,
                     cycle_count, cycle_count * 0.00001);
        end
    endtask

    initial begin
        rst     = 1'b1;
        in_we   = 1'b0;
        in_addr = 12'd0;
        in_data = 8'sd0;
        start   = 1'b0;

        repeat (5) @(posedge clk);
        rst = 1'b0;
        repeat (2) @(posedge clk);

        $display("=== MULAI SIMULASI RTL CNN CORE ===");
        run_single_image(0, "test_img_0.mem");
        run_single_image(1, "test_img_1.mem");
        run_single_image(2, "test_img_2.mem");
        run_single_image(3, "test_img_3.mem");
        run_single_image(4, "test_img_4.mem");
        $display("=== SIMULASI SELESAI ===");

        #50;
        $finish;
    end

endmodule