`timescale 1ns / 1ps

module tb_cnn_core;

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

    reg signed [7:0] img_mem [0:3071];

    cnn_core_top #(
        .MEM_PATH("C:/Users/A S U S/LSI/01_python_model/exported_hw_files/")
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

    initial clk = 1'b0;
    always #5 clk = ~clk;

    task run_loaded_image(input integer img_idx);
        integer i;
        begin
            for (i = 0; i < 3072; i = i + 1) begin
                @(negedge clk);
                in_we   = 1'b1;
                in_addr = i[11:0];
                in_data = img_mem[i];
            end
            @(negedge clk);
            in_we = 1'b0;

            @(negedge clk);
            start = 1'b1;
            @(posedge clk);
            @(negedge clk);
            start = 1'b0;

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
        $readmemh("C:/Users/A S U S/LSI/01_python_model/exported_hw_files/test_img_0.mem", img_mem);
        run_loaded_image(0);
        $readmemh("C:/Users/A S U S/LSI/01_python_model/exported_hw_files/test_img_1.mem", img_mem);
        run_loaded_image(1);
        $readmemh("C:/Users/A S U S/LSI/01_python_model/exported_hw_files/test_img_2.mem", img_mem);
        run_loaded_image(2);
        $readmemh("C:/Users/A S U S/LSI/01_python_model/exported_hw_files/test_img_3.mem", img_mem);
        run_loaded_image(3);
        $readmemh("C:/Users/A S U S/LSI/01_python_model/exported_hw_files/test_img_4.mem", img_mem);
        run_loaded_image(4);
        $display("=== SIMULASI SELESAI ===");

        #50;
        $finish;
    end

endmodule