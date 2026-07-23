const std = @import("std");
const fh = @cImport({
    @cInclude("main_cpu.h");
});
const graph_encode = @import("graph_encode");
const core_relational = @import("core_relational");
const graph_import = core_relational.graph_import;
const nsir = core_relational.nsir_core;
const r_gpu = core_relational.r_gpu;
const signal = core_relational.signal_propagation;
const chaos = core_relational.chaos_core;

const SelfSimilarRelationalGraph = nsir.SelfSimilarRelationalGraph;

const GOLDEN_RATIO_U64: u64 = 0x9E3779B97F4A7C15;

const Runtime = struct {
    cfg: ?*fh.struct_futhark_context_config,
    ctx: ?*fh.struct_futhark_context,

    fn create() !Runtime {
        const cfg = fh.futhark_context_config_new() orelse return error.FutharkConfigFailed;
        errdefer fh.futhark_context_config_free(cfg);
        const ctx = fh.futhark_context_new(cfg) orelse return error.FutharkContextFailed;
        if (fh.futhark_context_sync(ctx) != 0) {
            fh.futhark_context_free(ctx);
            fh.futhark_context_config_free(cfg);
            return error.FutharkSyncFailed;
        }
        return Runtime{ .cfg = cfg, .ctx = ctx };
    }

    fn destroy(self: *Runtime) void {
        if (self.ctx) |ctx| fh.futhark_context_free(ctx);
        if (self.cfg) |cfg| fh.futhark_context_config_free(cfg);
        self.ctx = null;
        self.cfg = null;
    }
};

fn makeHashes(allocator: std.mem.Allocator, n: usize) ![]u64 {
    const hashes = try allocator.alloc(u64, n);
    for (hashes, 0..) |*h, i| {
        h.* = @as(u64, i) *% GOLDEN_RATIO_U64;
    }
    return hashes;
}

fn expectNormalizedQubits(result: *const graph_encode.GraphHostResult) !void {
    const testing = std.testing;
    for (0..result.nodeCount()) |i| {
        const ra = result.re_a[i];
        const ia = result.im_a[i];
        const rb = result.re_b[i];
        const ib = result.im_b[i];
        try testing.expect(std.math.isFinite(ra));
        try testing.expect(std.math.isFinite(ia));
        try testing.expect(std.math.isFinite(rb));
        try testing.expect(std.math.isFinite(ib));
        const mag_sq: f64 = @as(f64, ra) * ra + @as(f64, ia) * ia + @as(f64, rb) * rb + @as(f64, ib) * ib;
        try testing.expectApproxEqAbs(@as(f64, 1.0), mag_sq, 1e-4);
    }
}

fn expectContract(allocator: std.mem.Allocator, hashes_in: []const u64, result: *const graph_encode.GraphHostResult) !void {
    const testing = std.testing;
    const n = hashes_in.len;
    try testing.expectEqual(n, result.nodeCount());
    try testing.expectEqual(try graph_import.edgeSlotCount(n), result.edgeSlotCount());
    try testing.expectEqualSlices(u64, hashes_in, result.hashes);

    const stats = try graph_import.validateGpuGraphOutput(
        result.hashes,
        result.re_a,
        result.im_a,
        result.re_b,
        result.im_b,
        result.edge_srcs,
        result.edge_tgts,
    );
    try testing.expectEqual(n, stats.node_count);
    try testing.expectEqual(try graph_import.expectedValidEdgeCount(n), stats.valid_edge_count);

    for (0..result.edgeSlotCount()) |slot| {
        const expected = try graph_import.expectedSlotEndpoints(slot);
        try testing.expectEqual(expected.source, result.edge_srcs[slot]);
        try testing.expectEqual(expected.target, result.edge_tgts[slot]);
    }
    try expectNormalizedQubits(result);
    _ = allocator;
}

test "encode against real futhark c backend for sizes 1 2 3 4 64" {
    const allocator = std.testing.allocator;
    var runtime = try Runtime.create();
    defer runtime.destroy();

    const sizes = [_]usize{ 1, 2, 3, 4, 64 };
    for (sizes) |n| {
        const hashes = try makeHashes(allocator, n);
        defer allocator.free(hashes);

        var diagnostics: graph_encode.GraphDiagnostics = undefined;
        var result = try graph_encode.encodeGraphBatch(@ptrCast(runtime.ctx), hashes, 0, &diagnostics);
        defer result.deinit();

        try expectContract(allocator, hashes, &result);

        const testing = std.testing;
        try testing.expectEqual(@as(i32, 0), diagnostics.status_code);
        try testing.expectEqual(@as(i32, 0), diagnostics.entry_returncode);
        try testing.expectEqual(@as(i32, 0), diagnostics.sync_returncode);
        try testing.expect(diagnostics.context_valid);
        try testing.expect(diagnostics.input_valid);
        try testing.expectEqual(@as(u32, 0x7f), diagnostics.output_valid_mask);
        for (0..5) |idx| {
            try testing.expectEqual(@as(i64, @intCast(n)), diagnostics.actual_shape[idx]);
        }
        const slots = try graph_import.edgeSlotCount(n);
        try testing.expectEqual(@as(i64, @intCast(slots)), diagnostics.actual_shape[5]);
        try testing.expectEqual(@as(i64, @intCast(slots)), diagnostics.actual_shape[6]);
    }
}

test "encode is deterministic and seed independent" {
    const testing = std.testing;
    const allocator = std.testing.allocator;
    var runtime = try Runtime.create();
    defer runtime.destroy();

    const hashes = try makeHashes(allocator, 32);
    defer allocator.free(hashes);

    var first = try graph_encode.encodeGraphBatch(@ptrCast(runtime.ctx), hashes, 0, null);
    defer first.deinit();
    var second = try graph_encode.encodeGraphBatch(@ptrCast(runtime.ctx), hashes, 0, null);
    defer second.deinit();
    var third = try graph_encode.encodeGraphBatch(@ptrCast(runtime.ctx), hashes, 987654321, null);
    defer third.deinit();

    try testing.expectEqualSlices(u64, first.hashes, second.hashes);
    try testing.expectEqualSlices(f32, first.re_a, second.re_a);
    try testing.expectEqualSlices(f32, first.im_a, second.im_a);
    try testing.expectEqualSlices(f32, first.re_b, second.re_b);
    try testing.expectEqualSlices(f32, first.im_b, second.im_b);
    try testing.expectEqualSlices(i64, first.edge_srcs, second.edge_srcs);
    try testing.expectEqualSlices(i64, first.edge_tgts, second.edge_tgts);

    try testing.expectEqualSlices(f32, first.re_a, third.re_a);
    try testing.expectEqualSlices(i64, first.edge_srcs, third.edge_srcs);
    try testing.expectEqualSlices(i64, first.edge_tgts, third.edge_tgts);
}

test "invalid inputs fail with explicit typed errors" {
    const testing = std.testing;
    const allocator = std.testing.allocator;
    var runtime = try Runtime.create();
    defer runtime.destroy();

    const hashes = try makeHashes(allocator, 4);
    defer allocator.free(hashes);

    var diagnostics: graph_encode.GraphDiagnostics = undefined;

    try testing.expectError(
        graph_encode.GraphEncodeError.GraphInvalidArgument,
        graph_encode.encodeGraphBatch(null, hashes, 0, &diagnostics),
    );
    try testing.expect(!diagnostics.context_valid);

    try testing.expectError(
        graph_encode.GraphEncodeError.GraphInvalidArgument,
        graph_encode.encodeGraphBatch(@ptrCast(runtime.ctx), &[_]u64{}, 0, &diagnostics),
    );
}

test "encoded output imports propagates and distributes identically on cpu" {
    const testing = std.testing;
    const allocator = std.testing.allocator;
    var runtime = try Runtime.create();
    defer runtime.destroy();

    const hashes = try makeHashes(allocator, 128);
    defer allocator.free(hashes);

    var result = try graph_encode.encodeGraphBatch(@ptrCast(runtime.ctx), hashes, 0, null);
    defer result.deinit();

    var graph = try SelfSimilarRelationalGraph.init(allocator);
    defer graph.deinit();

    const import_stats = try graph.bulkImportFromGPU(
        result.hashes,
        result.re_a,
        result.im_a,
        result.re_b,
        result.im_b,
        result.edge_srcs,
        result.edge_tgts,
    );
    try testing.expectEqual(@as(usize, 128), import_stats.node_count);
    try testing.expectEqual(try graph_import.expectedValidEdgeCount(128), import_stats.valid_edge_count);
    try graph.validateGraphIntegrity();

    var analyzer = chaos.DataFlowAnalyzer.init(allocator);
    defer analyzer.deinit();

    var engine = signal.SignalPropagationEngine.init(allocator, &graph, &analyzer);
    defer engine.deinit();
    try engine.propagateStep();
    try graph.validateGraphIntegrity();

    var rpgu = try r_gpu.RelationalGraphProcessingUnit.init(allocator, 2, 2);
    defer rpgu.deinit();
    const dist_stats = try rpgu.distributeGraph(&graph);
    try testing.expectEqual(@as(usize, 128), dist_stats.total_node_count);
    try testing.expectEqual(graph.edgeCount(), dist_stats.total_local_edge_count + dist_stats.cross_partition_edge_count);
}
