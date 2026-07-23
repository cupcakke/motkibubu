const std = @import("std");
const graph_import = @import("core_relational/graph_import.zig");
const nsir = @import("core_relational/nsir_core.zig");

const SelfSimilarRelationalGraph = nsir.SelfSimilarRelationalGraph;

comptime {
    _ = graph_import;
}

const GOLDEN_RATIO_U64: u64 = 0x9E3779B97F4A7C15;

fn deterministicHash(index: usize) u64 {
    return @as(u64, index) *% GOLDEN_RATIO_U64;
}

fn deterministicQubit(index: usize) [4]f32 {
    const base: f32 = @floatFromInt((index * 37) % 89);
    const ra = 0.5 + (base + 1.0) / 180.0;
    const ia = 0.4 + (base + 3.0) / 200.0;
    const rb = 0.3 + (base + 7.0) / 220.0;
    const ib = 0.2 + (base + 11.0) / 240.0;
    return .{ ra, ia, rb, ib };
}

const GpuFixture = struct {
    hashes: []u64,
    re_a: []f32,
    im_a: []f32,
    re_b: []f32,
    im_b: []f32,
    edge_srcs: []i64,
    edge_tgts: []i64,
    allocator: std.mem.Allocator,

    fn build(allocator: std.mem.Allocator, node_count: usize) !GpuFixture {
        const slots = try graph_import.edgeSlotCount(node_count);
        var fixture = GpuFixture{
            .hashes = try allocator.alloc(u64, node_count),
            .re_a = try allocator.alloc(f32, node_count),
            .im_a = try allocator.alloc(f32, node_count),
            .re_b = try allocator.alloc(f32, node_count),
            .im_b = try allocator.alloc(f32, node_count),
            .edge_srcs = try allocator.alloc(i64, slots),
            .edge_tgts = try allocator.alloc(i64, slots),
            .allocator = allocator,
        };
        for (0..node_count) |i| {
            fixture.hashes[i] = deterministicHash(i);
            const q = deterministicQubit(i);
            fixture.re_a[i] = q[0];
            fixture.im_a[i] = q[1];
            fixture.re_b[i] = q[2];
            fixture.im_b[i] = q[3];
        }
        for (0..slots) |slot| {
            const endpoints = try graph_import.expectedSlotEndpoints(slot);
            fixture.edge_srcs[slot] = endpoints.source;
            fixture.edge_tgts[slot] = endpoints.target;
        }
        return fixture;
    }

    fn deinit(self: *GpuFixture) void {
        self.allocator.free(self.hashes);
        self.allocator.free(self.re_a);
        self.allocator.free(self.im_a);
        self.allocator.free(self.re_b);
        self.allocator.free(self.im_b);
        self.allocator.free(self.edge_srcs);
        self.allocator.free(self.edge_tgts);
    }
};

fn expectImportStats(node_count: usize, stats: nsir.BulkImportStats) !void {
    const testing = std.testing;
    try testing.expectEqual(node_count, stats.node_count);
    try testing.expectEqual(try graph_import.edgeSlotCount(node_count), stats.edge_slot_count);
    try testing.expectEqual(try graph_import.expectedValidEdgeCount(node_count), stats.valid_edge_count);
    try testing.expectEqual(stats.edge_slot_count - stats.valid_edge_count, stats.sentinel_count);
}

test "bulk import sizes 1..4 medium and 50000 follow the output contract" {
    const testing = std.testing;
    const allocator = testing.allocator;

    const sizes = [_]usize{ 1, 2, 3, 4, 64, 50000 };
    for (sizes) |n| {
        var fixture = try GpuFixture.build(allocator, n);
        defer fixture.deinit();

        var graph = try SelfSimilarRelationalGraph.init(allocator);
        defer graph.deinit();

        const stats = try graph.bulkImportFromGPU(
            fixture.hashes,
            fixture.re_a,
            fixture.im_a,
            fixture.re_b,
            fixture.im_b,
            fixture.edge_srcs,
            fixture.edge_tgts,
        );
        try expectImportStats(n, stats);
        try testing.expectEqual(n, graph.nodeCount());
        try testing.expectEqual(try graph_import.expectedValidEdgeCount(n), graph.edgeCount());
        try graph.validateGraphIntegrity();
    }
}

test "bulk import determines identical node ids for identical hashes" {
    const testing = std.testing;
    const allocator = testing.allocator;

    var first = try GpuFixture.build(allocator, 16);
    defer first.deinit();
    var second = try GpuFixture.build(allocator, 16);
    defer second.deinit();

    var graph_a = try SelfSimilarRelationalGraph.init(allocator);
    defer graph_a.deinit();
    var graph_b = try SelfSimilarRelationalGraph.init(allocator);
    defer graph_b.deinit();

    _ = try graph_a.bulkImportFromGPU(first.hashes, first.re_a, first.im_a, first.re_b, first.im_b, first.edge_srcs, first.edge_tgts);
    _ = try graph_b.bulkImportFromGPU(second.hashes, second.re_a, second.im_a, second.re_b, second.im_b, second.edge_srcs, second.edge_tgts);

    var iter_a = graph_a.nodes.iterator();
    while (iter_a.next()) |entry| {
        try testing.expect(graph_b.nodes.contains(entry.key_ptr.*));
    }
}

test "bulk import rejects invalid inputs explicitly" {
    const testing = std.testing;
    const allocator = testing.allocator;

    var fixture = try GpuFixture.build(allocator, 8);
    defer fixture.deinit();

    {
        var graph = try SelfSimilarRelationalGraph.init(allocator);
        defer graph.deinit();
        try testing.expectError(graph_import.GraphImportError.EmptyGraphImport, graph.bulkImportFromGPU(
            &[_]u64{},
            &[_]f32{},
            &[_]f32{},
            &[_]f32{},
            &[_]f32{},
            &[_]i64{},
            &[_]i64{},
        ));
    }

    {
        var graph = try SelfSimilarRelationalGraph.init(allocator);
        defer graph.deinit();
        try testing.expectError(graph_import.GraphImportError.InvalidDimensions, graph.bulkImportFromGPU(
            fixture.hashes,
            fixture.re_a[0 .. fixture.re_a.len - 1],
            fixture.im_a,
            fixture.re_b,
            fixture.im_b,
            fixture.edge_srcs,
            fixture.edge_tgts,
        ));
    }

    {
        var graph = try SelfSimilarRelationalGraph.init(allocator);
        defer graph.deinit();
        var zero_ra = try allocator.dupe(f32, fixture.re_a);
        defer allocator.free(zero_ra);
        var zero_ia = try allocator.dupe(f32, fixture.im_a);
        defer allocator.free(zero_ia);
        var zero_rb = try allocator.dupe(f32, fixture.re_b);
        defer allocator.free(zero_rb);
        var zero_ib = try allocator.dupe(f32, fixture.im_b);
        defer allocator.free(zero_ib);
        zero_ra[3] = 0.0;
        zero_ia[3] = 0.0;
        zero_rb[3] = 0.0;
        zero_ib[3] = 0.0;
        try testing.expectError(graph_import.GraphImportError.NonPositiveMagnitude, graph.bulkImportFromGPU(
            fixture.hashes,
            zero_ra,
            zero_ia,
            zero_rb,
            zero_ib,
            fixture.edge_srcs,
            fixture.edge_tgts,
        ));
    }

    {
        var graph = try SelfSimilarRelationalGraph.init(allocator);
        defer graph.deinit();
        var nan_qubit = try allocator.dupe(f32, fixture.re_a);
        defer allocator.free(nan_qubit);
        nan_qubit[3] = std.math.nan(f32);
        try testing.expectError(graph_import.GraphImportError.NonFiniteQubitComponent, graph.bulkImportFromGPU(
            fixture.hashes,
            nan_qubit,
            fixture.im_a,
            fixture.re_b,
            fixture.im_b,
            fixture.edge_srcs,
            fixture.edge_tgts,
        ));
    }

    {
        var graph = try SelfSimilarRelationalGraph.init(allocator);
        defer graph.deinit();
        try testing.expectError(graph_import.GraphImportError.EdgeSlotBankLengthMismatch, graph.bulkImportFromGPU(
            fixture.hashes,
            fixture.re_a,
            fixture.im_a,
            fixture.re_b,
            fixture.im_b,
            fixture.edge_srcs[0 .. fixture.edge_srcs.len - 1],
            fixture.edge_tgts,
        ));
    }

    {
        var graph = try SelfSimilarRelationalGraph.init(allocator);
        defer graph.deinit();
        var mismatched_tgts = try allocator.dupe(i64, fixture.edge_tgts);
        defer allocator.free(mismatched_tgts);
        mismatched_tgts[0] = 5;
        try testing.expectError(graph_import.GraphImportError.MismatchedSentinelPair, graph.bulkImportFromGPU(
            fixture.hashes,
            fixture.re_a,
            fixture.im_a,
            fixture.re_b,
            fixture.im_b,
            fixture.edge_srcs,
            mismatched_tgts,
        ));
    }

    {
        var graph = try SelfSimilarRelationalGraph.init(allocator);
        defer graph.deinit();
        var dup_hashes = try allocator.dupe(u64, fixture.hashes);
        defer allocator.free(dup_hashes);
        dup_hashes[1] = dup_hashes[0];
        try testing.expectError(graph_import.GraphImportError.DuplicateNodeHash, graph.bulkImportFromGPU(
            dup_hashes,
            fixture.re_a,
            fixture.im_a,
            fixture.re_b,
            fixture.im_b,
            fixture.edge_srcs,
            fixture.edge_tgts,
        ));
    }
}

test "bulk import rejects rule-violating edge banks without partial mutation" {
    const testing = std.testing;
    const allocator = testing.allocator;

    var fixture = try GpuFixture.build(allocator, 8);
    defer fixture.deinit();

    var corrupted_srcs = try allocator.dupe(i64, fixture.edge_srcs);
    defer allocator.free(corrupted_srcs);
    corrupted_srcs[6] = 7;

    var graph = try SelfSimilarRelationalGraph.init(allocator);
    defer graph.deinit();

    try testing.expectError(graph_import.GraphImportError.EdgeRuleMismatch, graph.bulkImportFromGPU(
        fixture.hashes,
        fixture.re_a,
        fixture.im_a,
        fixture.re_b,
        fixture.im_b,
        corrupted_srcs,
        fixture.edge_tgts,
    ));
    try testing.expectEqual(@as(usize, 0), graph.nodeCount());
}

test "bulk import into occupied graph fails prevalidation without touching existing state" {
    const testing = std.testing;
    const allocator = testing.allocator;

    var fixture = try GpuFixture.build(allocator, 8);
    defer fixture.deinit();

    var graph = try SelfSimilarRelationalGraph.init(allocator);
    defer graph.deinit();

    const stats = try graph.bulkImportFromGPU(
        fixture.hashes,
        fixture.re_a,
        fixture.im_a,
        fixture.re_b,
        fixture.im_b,
        fixture.edge_srcs,
        fixture.edge_tgts,
    );
    const nodes_before = graph.nodeCount();
    try testing.expectEqual(@as(usize, 8), nodes_before);
    try testing.expectEqual(stats.valid_edge_count, graph.edgeCount());

    try testing.expectError(graph_import.GraphImportError.NodeAlreadyExists, graph.bulkImportFromGPU(
        fixture.hashes,
        fixture.re_a,
        fixture.im_a,
        fixture.re_b,
        fixture.im_b,
        fixture.edge_srcs,
        fixture.edge_tgts,
    ));
    try testing.expectEqual(nodes_before, graph.nodeCount());
    try graph.validateGraphIntegrity();
}

test "bulk import rolls back inserted nodes when allocation fails mid-import" {
    const testing = std.testing;
    const allocator = testing.allocator;

    var fixture = try GpuFixture.build(allocator, 64);
    defer fixture.deinit();

    var failing = std.testing.FailingAllocator.init(allocator, .{ .fail_index = std.math.maxInt(usize) });

    var graph = try SelfSimilarRelationalGraph.init(failing.allocator());
    defer graph.deinit();

    const pre_existing = try nsir.Node.init(allocator, "preexisting_node", "data", nsir.Qubit.initBasis0(), 0.0);
    try graph.addNode(pre_existing);
    const count_before = graph.nodeCount();

    var induced_failures: usize = 0;
    var attempts: usize = 0;
    while (attempts < 4096) : (attempts += 1) {
        failing.fail_index = failing.alloc_index;
        const result = graph.bulkImportFromGPU(
            fixture.hashes,
            fixture.re_a,
            fixture.im_a,
            fixture.re_b,
            fixture.im_b,
            fixture.edge_srcs,
            fixture.edge_tgts,
        );
        if (result) |stats| {
            try expectImportStats(64, stats);
            break;
        } else |err| {
            if (err != error.OutOfMemory) return err;
            induced_failures += 1;
            try testing.expect(graph.nodes.contains("preexisting_node"));
            try testing.expectEqual(count_before, graph.nodeCount());
            try graph.validateGraphIntegrity();
        }
    }
    try testing.expect(induced_failures > 0);
}

test "bulk import node id formatting matches 16 lower hex of hash" {
    const testing = std.testing;
    const allocator = testing.allocator;

    const hashes = [_]u64{0x0123456789ABCDEF};
    const ones = [_]f32{1.0};
    const zeros_f = [_]f32{0.0};
    const fixture_edges = [_]i64{ -1, -1, -1 };

    var graph = try SelfSimilarRelationalGraph.init(allocator);
    defer graph.deinit();

    const stats = try graph.bulkImportFromGPU(
        &hashes,
        &ones,
        &zeros_f,
        &zeros_f,
        &zeros_f,
        &fixture_edges,
        &fixture_edges,
    );
    try testing.expectEqual(@as(usize, 1), stats.node_count);
    try testing.expect(graph.nodes.contains("0123456789abcdef"));
}
