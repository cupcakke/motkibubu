const std = @import("std");

pub const c = @cImport({
    @cInclude("graph_bridge.h");
});

pub const OUTPUT_COUNT: usize = c.JAIDE_GRAPH_OUTPUT_COUNT;
pub const EDGE_SLOTS_PER_NODE: usize = c.JAIDE_GRAPH_EDGE_SLOTS_PER_NODE;

pub const GraphEncodeError = error{
    GraphInvalidArgument,
    GraphLengthOverflow,
    GraphByteCountOverflow,
    GraphHostAllocationFailed,
    GraphInputArrayCreationFailed,
    GraphEntryInvocationFailed,
    GraphContextSyncFailed,
    GraphNullHashesOutput,
    GraphNullReAOutput,
    GraphNullImAOutput,
    GraphNullReBOutput,
    GraphNullImBOutput,
    GraphNullEdgeSrcsOutput,
    GraphNullEdgeTgtsOutput,
    GraphHashesShapeMismatch,
    GraphReAShapeMismatch,
    GraphImAShapeMismatch,
    GraphReBShapeMismatch,
    GraphImBShapeMismatch,
    GraphEdgeSrcsShapeMismatch,
    GraphEdgeTgtsShapeMismatch,
    GraphHashesTransferFailed,
    GraphReATransferFailed,
    GraphImATransferFailed,
    GraphReBTransferFailed,
    GraphImBTransferFailed,
    GraphEdgeSrcsTransferFailed,
    GraphEdgeTgtsTransferFailed,
    GraphRuntimeError,
    GraphUnknownStatus,
};

fn errorForStatus(status: i32) GraphEncodeError {
    return switch (status) {
        c.JAIDE_GRAPH_INVALID_ARGUMENT => error.GraphInvalidArgument,
        c.JAIDE_GRAPH_LENGTH_OVERFLOW => error.GraphLengthOverflow,
        c.JAIDE_GRAPH_BYTE_COUNT_OVERFLOW => error.GraphByteCountOverflow,
        c.JAIDE_GRAPH_HOST_ALLOCATION_FAILED => error.GraphHostAllocationFailed,
        c.JAIDE_GRAPH_INPUT_ARRAY_CREATION_FAILED => error.GraphInputArrayCreationFailed,
        c.JAIDE_GRAPH_ENTRY_INVOCATION_FAILED => error.GraphEntryInvocationFailed,
        c.JAIDE_GRAPH_CONTEXT_SYNC_FAILED => error.GraphContextSyncFailed,
        c.JAIDE_GRAPH_NULL_HASHES_OUTPUT => error.GraphNullHashesOutput,
        c.JAIDE_GRAPH_NULL_RE_A_OUTPUT => error.GraphNullReAOutput,
        c.JAIDE_GRAPH_NULL_IM_A_OUTPUT => error.GraphNullImAOutput,
        c.JAIDE_GRAPH_NULL_RE_B_OUTPUT => error.GraphNullReBOutput,
        c.JAIDE_GRAPH_NULL_IM_B_OUTPUT => error.GraphNullImBOutput,
        c.JAIDE_GRAPH_NULL_EDGE_SRCS_OUTPUT => error.GraphNullEdgeSrcsOutput,
        c.JAIDE_GRAPH_NULL_EDGE_TGTS_OUTPUT => error.GraphNullEdgeTgtsOutput,
        c.JAIDE_GRAPH_HASHES_SHAPE_MISMATCH => error.GraphHashesShapeMismatch,
        c.JAIDE_GRAPH_RE_A_SHAPE_MISMATCH => error.GraphReAShapeMismatch,
        c.JAIDE_GRAPH_IM_A_SHAPE_MISMATCH => error.GraphImAShapeMismatch,
        c.JAIDE_GRAPH_RE_B_SHAPE_MISMATCH => error.GraphReBShapeMismatch,
        c.JAIDE_GRAPH_IM_B_SHAPE_MISMATCH => error.GraphImBShapeMismatch,
        c.JAIDE_GRAPH_EDGE_SRCS_SHAPE_MISMATCH => error.GraphEdgeSrcsShapeMismatch,
        c.JAIDE_GRAPH_EDGE_TGTS_SHAPE_MISMATCH => error.GraphEdgeTgtsShapeMismatch,
        c.JAIDE_GRAPH_HASHES_TRANSFER_FAILED => error.GraphHashesTransferFailed,
        c.JAIDE_GRAPH_RE_A_TRANSFER_FAILED => error.GraphReATransferFailed,
        c.JAIDE_GRAPH_IM_A_TRANSFER_FAILED => error.GraphImATransferFailed,
        c.JAIDE_GRAPH_RE_B_TRANSFER_FAILED => error.GraphReBTransferFailed,
        c.JAIDE_GRAPH_IM_B_TRANSFER_FAILED => error.GraphImBTransferFailed,
        c.JAIDE_GRAPH_EDGE_SRCS_TRANSFER_FAILED => error.GraphEdgeSrcsTransferFailed,
        c.JAIDE_GRAPH_EDGE_TGTS_TRANSFER_FAILED => error.GraphEdgeTgtsTransferFailed,
        c.JAIDE_GRAPH_RUNTIME_ERROR => error.GraphRuntimeError,
        else => error.GraphUnknownStatus,
    };
}

pub const GraphDiagnostics = struct {
    status_code: i32,
    status_name: []const u8,
    entry_returncode: i32,
    sync_returncode: i32,
    context_valid: bool,
    input_valid: bool,
    output_valid_mask: u32,
    sample_count: u64,
    expected_shape: [OUTPUT_COUNT]i64,
    actual_shape: [OUTPUT_COUNT]i64,
    futhark_error_buf: [c.JAIDE_GRAPH_ERROR_BUFFER_LENGTH]u8,

    pub fn futharkError(self: *const GraphDiagnostics) []const u8 {
        return std.mem.sliceTo(&self.futhark_error_buf, 0);
    }

    pub fn outputValid(self: *const GraphDiagnostics, index: usize) bool {
        if (index >= OUTPUT_COUNT) return false;
        return (self.output_valid_mask & (@as(u32, 1) << @intCast(index))) != 0;
    }

    fn fromBridge(raw: *const c.struct_JaideGraphDiagnostics) GraphDiagnostics {
        var diag = GraphDiagnostics{
            .status_code = raw.status,
            .status_name = "",
            .entry_returncode = raw.entry_returncode,
            .sync_returncode = raw.sync_returncode,
            .context_valid = raw.context_valid != 0,
            .input_valid = raw.input_valid != 0,
            .output_valid_mask = raw.output_valid_mask,
            .sample_count = raw.sample_count,
            .expected_shape = undefined,
            .actual_shape = undefined,
            .futhark_error_buf = undefined,
        };
        @memcpy(&diag.expected_shape, &raw.expected_shape);
        @memcpy(&diag.actual_shape, &raw.actual_shape);
        @memcpy(&diag.futhark_error_buf, &raw.futhark_error);
        diag.status_name = std.mem.span(c.jaide_graph_status_name(raw.status));
        return diag;
    }
};

pub const GraphHostResult = struct {
    raw: c.struct_JaideGraphOutput,
    hashes: []u64,
    re_a: []f32,
    im_a: []f32,
    re_b: []f32,
    im_b: []f32,
    edge_srcs: []i64,
    edge_tgts: []i64,
    released: bool,

    pub fn deinit(self: *GraphHostResult) void {
        if (!self.released) {
            c.jaide_graph_output_release(&self.raw);
            self.released = true;
        }
        self.hashes = &[_]u64{};
        self.re_a = &[_]f32{};
        self.im_a = &[_]f32{};
        self.re_b = &[_]f32{};
        self.im_b = &[_]f32{};
        self.edge_srcs = &[_]i64{};
        self.edge_tgts = &[_]i64{};
    }

    pub fn nodeCount(self: *const GraphHostResult) usize {
        return @intCast(self.raw.node_count);
    }

    pub fn edgeSlotCount(self: *const GraphHostResult) usize {
        return @intCast(self.raw.edge_slot_count);
    }
};

pub fn encodeGraphBatch(
    ctx: ?*anyopaque,
    hashes: []const u64,
    seed: u64,
    diagnostics: ?*GraphDiagnostics,
) GraphEncodeError!GraphHostResult {
    var out: c.struct_JaideGraphOutput = std.mem.zeroes(c.struct_JaideGraphOutput);
    var diag: c.struct_JaideGraphDiagnostics = std.mem.zeroes(c.struct_JaideGraphDiagnostics);

    const ctx_bridge: ?*c.struct_futhark_context = @ptrCast(@alignCast(ctx));
    const status = c.jaide_graph_batch_encode(
        ctx_bridge,
        hashes.ptr,
        @intCast(hashes.len),
        seed,
        &out,
        &diag,
    );

    const failed = status != c.JAIDE_GRAPH_OK;
    if (diagnostics) |diag_out| {
        diag_out.* = GraphDiagnostics.fromBridge(&diag);
    }
    if (failed) {
        return errorForStatus(status);
    }

    const node_count: usize = @intCast(out.node_count);
    const slot_count: usize = @intCast(out.edge_slot_count);
    return GraphHostResult{
        .raw = out,
        .hashes = out.hashes[0..node_count],
        .re_a = out.re_a[0..node_count],
        .im_a = out.im_a[0..node_count],
        .re_b = out.re_b[0..node_count],
        .im_b = out.im_b[0..node_count],
        .edge_srcs = out.edge_srcs[0..slot_count],
        .edge_tgts = out.edge_tgts[0..slot_count],
        .released = false,
    };
}
