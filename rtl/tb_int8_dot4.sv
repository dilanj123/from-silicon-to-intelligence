// Self-checking testbench for int8_dot4.
//
// Vectors come from a file (default rtl/int8_vectors.txt, override
// with +vectors=<path>), generated from the Python reference model.
// First line is the exact vector count; each following line is one
// dot product. Any malformed input, wrong result, or broken
// handshake is $fatal -- a truncated or corrupted file can never
// print PASS. Protocol checks (valid bubbles, start-while-busy
// ignored, reset mid-run) run after the vectors.
//
// Run from the repo root (or scripts/run_rtl_tests.sh):
//   iverilog -g2012 -o /tmp/tb_int8 rtl/int8_dot4.sv rtl/tb_int8_dot4.sv
//   vvp /tmp/tb_int8

`timescale 1ns / 1ps

module tb_int8_dot4;
    logic clk = 0;
    logic rst_n = 0;
    logic start = 0;
    logic signed [31:0] bias_in = 0;
    logic [4:0] shift_in = 0;
    logic relu_in = 0;
    logic in_valid = 0;
    logic in_last = 0;
    logic [31:0] a_in = 0;
    logic [31:0] b_in = 0;
    logic busy, done;
    logic signed [7:0] result;

    int8_dot4 dut (
        .clk(clk), .rst_n(rst_n), .start(start),
        .bias_in(bias_in), .shift_in(shift_in), .relu_in(relu_in),
        .in_valid(in_valid), .in_last(in_last),
        .a_in(a_in), .b_in(b_in),
        .busy(busy), .done(done), .result(result)
    );

    always #5 clk = ~clk;

    integer fd, code, n, bias, shift, relu, expected, total, vec;
    integer a_vals [4096];
    integer b_vals [4096];
    integer i, group, lane, passed;
    reg [1023:0] vec_path;

    task automatic fail(input [1023:0] msg);
        begin
            $display("FAIL: %0s (vector %0d)", msg, vec);
            $fatal(1, "int8_dot4 testbench failure");
        end
    endtask

    // Run one dot product from a_vals/b_vals and check the handshake:
    // busy rises after start, done pulses exactly on the last group
    // with the result, then done drops and busy stays low.
    task automatic run_one(input integer nn, input integer bb,
                           input integer ss, input integer rr,
                           input integer want, input integer bubbles);
        begin
            @(negedge clk);
            bias_in = bb; shift_in = ss[4:0]; relu_in = rr[0]; start = 1;
            in_valid = 0; in_last = 0;
            @(negedge clk) start = 0;
            if (busy !== 1'b1) fail("busy did not rise after start");
            if (done !== 1'b0) fail("done high before last group");
            for (group = 0; group < nn / 4; group = group + 1) begin
                if (bubbles && group == 1) begin
                    in_valid = 0; in_last = 0;   // one idle cycle
                    @(negedge clk);
                    if (busy !== 1'b1) fail("busy dropped during bubble");
                    if (done !== 1'b0) fail("done during bubble");
                end
                a_in = 0; b_in = 0;
                for (lane = 0; lane < 4; lane = lane + 1) begin
                    a_in[8*lane +: 8] = a_vals[group*4 + lane][7:0];
                    b_in[8*lane +: 8] = b_vals[group*4 + lane][7:0];
                end
                in_valid = 1;
                in_last = (group == nn / 4 - 1);
                @(negedge clk);
                if (group < nn / 4 - 1) begin
                    if (done !== 1'b0) fail("done before last group");
                    if (busy !== 1'b1) fail("busy dropped mid-run");
                end
            end
            in_valid = 0; in_last = 0;
            if (done !== 1'b1) fail("done did not pulse on last group");
            if (busy !== 1'b0) fail("busy still high after done");
            if (result !== want[7:0]) begin
                $display("FAIL: n=%0d bias=%0d shift=%0d relu=%0d got %0d want %0d",
                         nn, bb, ss, rr, result, want);
                $fatal(1, "result mismatch");
            end
            @(negedge clk);
            if (done !== 1'b0) fail("done did not drop after one cycle");
        end
    endtask

    initial begin
        if (!$value$plusargs("vectors=%s", vec_path))
            vec_path = "rtl/int8_vectors.txt";
        fd = $fopen(vec_path, "r");
        if (fd == 0) begin
            $display("FAIL: cannot open %0s (run from repo root)", vec_path);
            $fatal(1, "no vector file");
        end
        code = $fscanf(fd, "%d", total);
        if (code != 1 || total <= 0) begin
            $display("FAIL: bad vector count line");
            $fatal(1, "bad vector count");
        end
        passed = 0;
        @(negedge clk) rst_n = 1;

        for (vec = 0; vec < total; vec = vec + 1) begin
            code = $fscanf(fd, "%d %d %d %d %d",
                           n, bias, shift, relu, expected);
            if (code != 5) fail("malformed or truncated vector header");
            if (n % 4 != 0 || n < 4 || n > 4096) fail("bad n");
            if (shift < 0 || shift > 31) fail("bad shift");
            if (relu != 0 && relu != 1) fail("bad relu");
            if (expected < -128 || expected > 127) fail("bad expected");
            for (i = 0; i < n; i = i + 1) begin
                code = $fscanf(fd, "%d %d", a_vals[i], b_vals[i]);
                if (code != 2) fail("malformed or truncated operand pair");
                if (a_vals[i] < -128 || a_vals[i] > 127) fail("a not INT8");
                if (b_vals[i] < -128 || b_vals[i] > 127) fail("b not INT8");
            end
            // Bubbles on every third vector, so they are exercised
            // across widths without slowing the whole run.
            run_one(n, bias, shift, relu, expected, (vec % 3 == 0));
            passed = passed + 1;
        end
        if (passed != total) fail("vector count mismatch");
        // No surplus records: a reduced header count with extra
        // vectors after it must fail, not pass a smaller test set.
        code = $fscanf(fd, "%s", vec_path);
        if (code == 1) fail("surplus records after declared vector count");
        $fclose(fd);

        // Protocol: start while busy is ignored (bias must not reload).
        // Non-saturating on purpose: 8*1=8, but a wrongly reloaded
        // bias of 100 would give 108 -- a saturated expected value
        // (the old 800->127 case) could not tell the two apart.
        vec = -1;
        @(negedge clk);
        bias_in = 0; shift_in = 0; relu_in = 0; start = 1;
        @(negedge clk) start = 0;
        a_in = {8'd1, 8'd1, 8'd1, 8'd1};
        b_in = {8'd1, 8'd1, 8'd1, 8'd1};
        in_valid = 1; in_last = 0;
        @(negedge clk);
        in_valid = 0; start = 1; bias_in = 100;  // must be ignored
        @(negedge clk) start = 0;
        in_valid = 1; in_last = 1;
        @(negedge clk);
        in_valid = 0; in_last = 0;
        if (done !== 1'b1 || result !== 8'sd8)
            fail("start-while-busy was not ignored");

        // Protocol: reset mid-run aborts to idle, then a fresh run works.
        @(negedge clk);
        bias_in = 5; shift_in = 0; relu_in = 0; start = 1;
        @(negedge clk) start = 0;
        in_valid = 1; in_last = 0;
        @(negedge clk);
        in_valid = 0; rst_n = 0;
        @(negedge clk);
        if (busy !== 1'b0 || done !== 1'b0 || result !== 8'sd0)
            fail("reset mid-run did not clear state");
        rst_n = 1;
        for (i = 0; i < 4; i = i + 1) begin a_vals[i] = 2; b_vals[i] = 3; end
        run_one(4, 1, 0, 0, 25, 0);

        $display("int8_dot4: %0d vectors passed, protocol checks passed", passed);
        $display("INT8_DOT4_PASS");
        $finish;
    end
endmodule
