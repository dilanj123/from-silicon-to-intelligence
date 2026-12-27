// int8_dot4: one output neuron of an INT8 neural-network layer.
//
// It takes four activation/weight pairs per cycle, multiplies them
// (signed INT8 x signed INT8), and adds the products into a signed
// INT32 accumulator. When the caller says "last", the bias is added,
// the accumulator is shifted right with rounding, saturated to
// INT8, and optionally passed through ReLU.
//
// This matches src/int8_reference.py exactly: symmetric INT8,
// power-of-two scales (so requantising is a shift), round half away
// from zero, saturate to [-128, 127]. The testbench checks the two
// agree bit for bit.
//
// Interface:
//   start      pulse to begin a new dot product (loads bias/shift/relu);
//              ignored while busy (restart requires reset or done)
// Legal domain: shift 0..31 (right shift only), bias and the final
// accumulator (bias + products) inside signed INT32 -- the caller
// must guarantee that; the accumulator wraps outside it. Reset
// during execution aborts to idle with result 0. in_valid bubbles
// are allowed: busy holds, nothing accumulates.
//   in_valid   four pairs on a_in/b_in are valid this cycle
//   in_last    this is the final group of four (pad with zeros)
//   done       pulses for one cycle with result valid
//
// A 40-input neuron takes 10 cycles, a 64-input neuron 16 cycles.
// No claim is made that this is faster than a CPU for a tiny model;
// it is the hardware half of a bit-exact quantisation chain.

module int8_dot4 (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               start,
    input  logic signed [31:0] bias_in,
    input  logic        [4:0]  shift_in,
    input  logic               relu_in,
    input  logic               in_valid,
    input  logic               in_last,
    input  logic [31:0]        a_in,  // four INT8 lanes, lane 0 in [7:0]
    input  logic [31:0]        b_in,
    output logic               busy,
    output logic               done,
    output logic signed [7:0]  result
);

    logic signed [31:0] acc;
    logic        [4:0]  shift_q;
    logic               relu_q;

    // Four signed 8x8 products, sign-extended and summed. The widest
    // product is (-128)*(-128) = 16384, so four of them fit easily
    // in 32 bits; the accumulator headroom is for long dot products.
    logic signed [31:0] group_sum;
    always_comb begin
        group_sum = 32'sd0;
        for (int i = 0; i < 4; i++) begin
            group_sum = group_sum
                + 32'($signed(a_in[8*i +: 8])) * 32'($signed(b_in[8*i +: 8]));
        end
    end

    // Requantise: round half away from zero, then saturate.
    // Intermediates are 64-bit: with a 32-bit magnitude, adding the
    // rounding half at INT32_MAX overflows, and negating INT32_MIN
    // has no 32-bit answer. Widening makes both exact.
    function automatic logic signed [7:0] requantise(
        input logic signed [31:0] value,
        input logic        [4:0]  shift,
        input logic               relu
    );
        logic signed [63:0] wide;
        logic signed [63:0] magnitude;
        logic signed [63:0] rounded;
        begin
            wide = 64'(value);
            if (shift == 0) begin
                rounded = wide;
            end else begin
                magnitude = (wide >= 0 ? wide : -wide);
                magnitude = (magnitude + (64'sd1 <<< (shift - 1))) >>> shift;
                rounded = (wide >= 0 ? magnitude : -magnitude);
            end
            if (rounded > 127)
                rounded = 127;
            else if (rounded < -128)
                rounded = -128;
            if (relu && rounded < 0)
                rounded = 0;
            requantise = rounded[7:0];
        end
    endfunction

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc     <= 32'sd0;
            shift_q <= 5'd0;
            relu_q  <= 1'b0;
            busy    <= 1'b0;
            done    <= 1'b0;
            result  <= 8'sd0;
        end else begin
            done <= 1'b0;
            if (start && !busy) begin
                acc     <= bias_in;
                shift_q <= shift_in;
                relu_q  <= relu_in;
                busy    <= 1'b1;
            end else if (busy && in_valid) begin
                if (in_last) begin
                    result <= requantise(acc + group_sum, shift_q, relu_q);
                    busy   <= 1'b0;
                    done   <= 1'b1;
                end else begin
                    acc <= acc + group_sum;
                end
            end
        end
    end

endmodule
