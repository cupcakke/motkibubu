const std = @import("std");
const r_gpu = @import("core_relational/r_gpu.zig");
const nsir = @import("core_relational/nsir_core.zig");

const SelfSimilarRelationalGraph = nsir.SelfSimilarRelationalGraph;
const RelationalGraphProcessingUnit = r_gpu.RelationalGraphProcessingUnit;
const Complex = std.math.Complex;

comptime {
    _ = r_gpu;
}

fn makeNodeId(buf: *[16]u8, index: usize) []const u8 {
    return std.fmt.bufPrint(buf, "node{d:0>12}", .{index}) catch unreachable;
}

fn buildChainedGraph(allocator: std.mem.Allocator, node_count: usize) !SelfSimilarRelationalGraph {
    var graph = try SelfSimilarRelationalGraph.init(allocator);
    errdefer graph.deinit();

    var id_bufs = try allocator.alloc([16]u8, node_count);
    defer allocator.free(id_bufs);
    for (0..node_count, id_bufs) |i, *buf| {
        _ = makeNodeId(buf, i);
        const node = try nsir.Node.init(allocator, buf, buf, nsir.Qubit.initBasis0(), 0.0);
        try graph.addNode(node);
    }
    var i: usize = 1;
    while (i < node_count) : (i += 1) {
        const e = try nsir.Edge.init(
            allocator,
            &id_bufs[i],
            &id_bufs[i - 1],
            .coherent,
            0.5,
            Complex(f64).init(0.0, 0.0),
            0.0,
        );
        try graph.addEdge(&id_bufs[i], &id_bufs[i - 1], e);
        if (i >= 2) {
            const e2 = try nsir.Edge.init(
                allocator,
                &id_bufs[i],
                &id_bufs[i - 2],
                .coherent,
                0.25,
                Complex(f64).init(0.0, 0.0),
                0.0,
            );
            try graph.addEdge(&id_bufs[i], &id_bufs[i - 2], e2);
        }
    }
    return graph;
}

fn expectValidDistribution(
    rpgu: *RelationalGraphProcessingUnit,
    graph: *SelfSimilarRelationalGraph,
    stats: r_gpu.GraphDistributionStats,
) !void {
    const testing = std.testing;
    try testing.expect(stats.active_core_count > 0);
    try testing.expectEqual(graph.nodeCount(), stats.total_node_count);
    try testing.expectEqual(graph.edgeCount(), stats.total_local_edge_count + stats.cross_partition_edge_count);

    var coverage = std.StringHashMap(void).init(testing.allocator);
    defer coverage.deinit();
    var total_local: usize = 0;
    var core_iter = rpgu.noc.cores.iterator();
    while (core_iter.next()) |entry| {
        const core = entry.value_ptr;
        try testing.expect(core.local_graph != null);
        const local = core.local_graph.?;
        total_local += local.nodeCount();
        try local.validateGraphIntegrity();
        if (core.state == .power_gated) {
            try testing.expectEqual(@as(usize, 0), local.nodeCount());
            continue;
        }
        var node_iter = local.nodes.iterator();
        while (node_iter.next()) |node_entry| {
            try testing.expect(graph.nodes.contains(node_entry.key_ptr.*));
            const gop = try coverage.getOrPut(try testing.allocator.dupe(u8, node_entry.key_ptr.*));
            try testing.expect(!gop.found_existing);
        }
    }
    defer {
        var key_iter = coverage.keyIterator();
        while (key_iter.next()) |key| {
            testing.allocator.free(key.*);
        }
    }
    try testing.expectEqual(graph.nodeCount(), coverage.count());
    try testing.expectEqual(graph.nodeCount(), total_local);
}

test "distributeGraph conservation coverage and integrity" {
    const testing = std.testing;
    const allocator = testing.allocator;

    var rpgu = try RelationalGraphProcessingUnit.init(allocator, 2, 2);
    defer rpgu.deinit();

    var graph = try buildChainedGraph(allocator, 37);
    defer graph.deinit();

    const stats = try rpgu.distributeGraph(&graph);
    try testing.expectEqual(@as(usize, 4), stats.active_core_count);
    try testing.expect(stats.cross_partition_edge_count > 0);
    try expectValidDistribution(&rpgu, &graph, stats);
}

test "distributeGraph is deterministic across identical units" {
    const testing = std.testing;
    const allocator = testing.allocator;

    var first = try RelationalGraphProcessingUnit.init(allocator, 2, 2);
    defer first.deinit();
    var second = try RelationalGraphProcessingUnit.init(allocator, 2, 2);
    defer second.deinit();

    var graph = try buildChainedGraph(allocator, 29);
    defer graph.deinit();

    const stats_first = try first.distributeGraph(&graph);
    const stats_second = try second.distributeGraph(&graph);
    try testing.expectEqual(stats_first.total_node_count, stats_second.total_node_count);
    try testing.expectEqual(stats_first.total_local_edge_count, stats_second.total_local_edge_count);
    try testing.expectEqual(stats_first.cross_partition_edge_count, stats_second.cross_partition_edge_count);

    var core_id: usize = 0;
    while (core_id < 4) : (core_id += 1) {
        const core_a = first.noc.getCore(core_id).?;
        const core_b = second.noc.getCore(core_id).?;
        try testing.expectEqual(core_a.local_graph.?.nodeCount(), core_b.local_graph.?.nodeCount());
        try testing.expectEqual(core_a.local_graph.?.edgeCount(), core_b.local_graph.?.edgeCount());
        var node_iter = core_a.local_graph.?.nodes.iterator();
        while (node_iter.next()) |entry| {
            try testing.expect(core_b.local_graph.?.nodes.contains(entry.key_ptr.*));
        }
    }
}

test "distributeGraph failure preserves previously distributed graphs" {
    const testing = std.testing;
    const allocator = testing.allocator;

    var failing = std.testing.FailingAllocator.init(allocator, .{ .fail_index = std.math.maxInt(usize) });

    var rpgu = try RelationalGraphProcessingUnit.init(failing.allocator(), 2, 2);
    defer rpgu.deinit();

    var graph = try buildChainedGraph(allocator, 41);
    defer graph.deinit();

    const initial_stats = try rpgu.distributeGraph(&graph);

    var expected_ptrs: [4]?*SelfSimilarRelationalGraph = .{ null, null, null, null };
    var expected_counts: [4]usize = .{ 0, 0, 0, 0 };
    for (0..4) |core_id| {
        const core = rpgu.noc.getCore(core_id).?;
        expected_ptrs[core_id] = core.local_graph;
        expected_counts[core_id] = core.local_graph.?.nodeCount();
    }

    var induced_failures: usize = 0;
    var attempts: usize = 0;
    while (attempts < 4096) : (attempts += 1) {
        failing.fail_index = failing.alloc_index;
        const result = rpgu.distributeGraph(&graph);
        if (result) |stats| {
            try expectValidDistribution(&rpgu, &graph, stats);
            break;
        } else |err| {
            if (err != error.OutOfMemory) return err;
            induced_failures += 1;
            for (0..4) |core_id| {
                const core = rpgu.noc.getCore(core_id).?;
                try testing.expectEqual(expected_ptrs[core_id], core.local_graph);
                try testing.expectEqual(expected_counts[core_id], core.local_graph.?.nodeCount());
            }
        }
    }
    try testing.expect(induced_failures > 0);

    const final_stats = initial_stats;
    try testing.expectEqual(graph.nodeCount(), final_stats.total_node_count);
}

test "distributeGraph on an empty graph yields empty local graphs" {
    const testing = std.testing;
    const allocator = testing.allocator;

    var rpgu = try RelationalGraphProcessingUnit.init(allocator, 2, 2);
    defer rpgu.deinit();

    var graph = try SelfSimilarRelationalGraph.init(allocator);
    defer graph.deinit();

    const stats = try rpgu.distributeGraph(&graph);
    try testing.expectEqual(@as(usize, 0), stats.total_node_count);
    try testing.expectEqual(@as(usize, 0), stats.total_local_edge_count);
    try testing.expectEqual(@as(usize, 0), stats.cross_partition_edge_count);
    var core_iter = rpgu.noc.cores.iterator();
    while (core_iter.next()) |entry| {
        try testing.expect(entry.value_ptr.local_graph != null);
        try testing.expectEqual(@as(usize, 0), entry.value_ptr.local_graph.?.nodeCount());
    }
}

test "distributeGraph with every core power gated fails explicitly" {
    const testing = std.testing;
    const allocator = testing.allocator;

    var rpgu = try RelationalGraphProcessingUnit.init(allocator, 2, 2);
    defer rpgu.deinit();

    var graph = try buildChainedGraph(allocator, 4);
    defer graph.deinit();

    var core_iter = rpgu.noc.cores.iterator();
    while (core_iter.next()) |entry| {
        entry.value_ptr.state = .power_gated;
    }

    try testing.expectError(error.NoActiveCoresAvailable, rpgu.distributeGraph(&graph));
}
