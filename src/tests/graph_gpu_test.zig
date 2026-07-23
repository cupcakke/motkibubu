const std = @import("std");
const fh = @cImport({
    @cInclude("main_gpu.h");
});
const graph_encode = @import("graph_encode");
const core_relational = @import("core_relational");
const graph_import = core_relational.graph_import;
const nsir = core_relational.nsir_core;
const r_gpu = core_relational.r_gpu;
const signal = core_relational.signal_propagation;
const chaos = core_relational.chaos_core;
const gpu_coordinator = @import("gpu_coordinator");
const nccl = gpu_coordinator.nccl_bindings;

const SelfSimilarRelationalGraph = nsir.SelfSimilarRelationalGraph;

const GOLDEN_RATIO_U64: u64 = 0x9E3779B97F4A7C15;
const BENCH_SAMPLE_COUNT: usize = 50000;

var fail_count: usize = 0;

fn fail(comptime fmt: []const u8, args: anytype) noreturn {
    fail_count += 1;
    std.debug.print("GRAPH_GPU_TEST_FAIL " ++ fmt ++ "\n", args);
    std.process.exit(1);
}

fn stageOk(name: []const u8) void {
    std.debug.print("GRAPH_GPU_TEST_STAGE name={s} status=ok\n", .{name});
}

fn makeHashes(allocator: std.mem.Allocator, n: usize) ![]u64 {
    const hashes = try allocator.alloc(u64, n);
    for (hashes, 0..) |*h, i| {
        h.* = @as(u64, i) *% GOLDEN_RATIO_U64;
    }
    return hashes;
}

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

fn expectEncodeContract(
    hashes_in: []const u64,
    result: *const graph_encode.GraphHostResult,
    diagnostics: *const graph_encode.GraphDiagnostics,
) !void {
    const n = hashes_in.len;
    if (result.nodeCount() != n) fail("node_count mismatch expected={d} actual={d}", .{ n, result.nodeCount() });
    const expected_slots = try graph_import.edgeSlotCount(n);
    if (result.edgeSlotCount() != expected_slots) fail("edge_slot_count mismatch expected={d} actual={d}", .{ expected_slots, result.edgeSlotCount() });
    if (!std.mem.eql(u64, hashes_in, result.hashes)) fail("hashes output does not echo input", .{});

    const stats = graph_import.validateGpuGraphOutput(
        result.hashes,
        result.re_a,
        result.im_a,
        result.re_b,
        result.im_b,
        result.edge_srcs,
        result.edge_tgts,
    ) catch |err| fail("validateGpuGraphOutput rejected kernel output: {s}", .{@errorName(err)});

    const expected_valid = try graph_import.expectedValidEdgeCount(n);
    if (stats.valid_edge_count != expected_valid) {
        fail("valid_edge_count mismatch expected={d} actual={d}", .{ expected_valid, stats.valid_edge_count });
    }

    for (0..result.edgeSlotCount()) |slot| {
        const expected = try graph_import.expectedSlotEndpoints(slot);
        if (result.edge_srcs[slot] != expected.source or result.edge_tgts[slot] != expected.target) {
            fail("edge slot {d} mismatch expected=({d},{d}) actual=({d},{d})", .{ slot, expected.source, expected.target, result.edge_srcs[slot], result.edge_tgts[slot] });
        }
    }
    for (0..n) |i| {
        const ra = result.re_a[i];
        const ia = result.im_a[i];
        const rb = result.re_b[i];
        const ib = result.im_b[i];
        if (!std.math.isFinite(ra) or !std.math.isFinite(ia) or !std.math.isFinite(rb) or !std.math.isFinite(ib)) {
            fail("non-finite qubit component at index {d}", .{i});
        }
        const mag_sq: f64 = @as(f64, ra) * ra + @as(f64, ia) * ia + @as(f64, rb) * rb + @as(f64, ib) * ib;
        if (@abs(mag_sq - 1.0) > 1e-4) fail("qubit {d} not normalized: |q|^2={d}", .{ i, mag_sq });
    }

    if (diagnostics.status_code != 0 or diagnostics.entry_returncode != 0 or diagnostics.sync_returncode != 0) {
        fail("diagnostics indicate failure status={d} entry_rc={d} sync_rc={d}", .{ diagnostics.status_code, diagnostics.entry_returncode, diagnostics.sync_returncode });
    }
    if (!diagnostics.context_valid or !diagnostics.input_valid or diagnostics.output_valid_mask != 0x7f) {
        fail("diagnostics handle validity incomplete mask=0x{x:0>2}", .{diagnostics.output_valid_mask});
    }
}

fn runCoordinatorChecks(allocator: std.mem.Allocator) !void {
    _ = allocator;

    const bad_world = gpu_coordinator.GPUCoordinator.init(std.heap.page_allocator, 0, 0, 0, null);
    if (bad_world) |_| {
        fail("init accepted world_size=0", .{});
    } else |err| {
        if (err != error.InvalidWorldSize) fail("world_size=0 produced wrong error: {s}", .{@errorName(err)});
    }

    const bad_rank = gpu_coordinator.GPUCoordinator.init(std.heap.page_allocator, 1, 1, 0, null);
    if (bad_rank) |_| {
        fail("init accepted rank >= world_size", .{});
    } else |err| {
        if (err != error.InvalidRank) fail("rank >= world_size produced wrong error: {s}", .{@errorName(err)});
    }

    const missing_id = gpu_coordinator.GPUCoordinator.init(std.heap.page_allocator, 2, 0, 0, null);
    if (missing_id) |*c| {
        var fixed = c.*;
        fixed.deinit();
        fail("distributed init accepted missing NCCL unique id", .{});
    } else |err| {
        if (err != error.NcclUniqueIdRequired) fail("missing NCCL id produced wrong error: {s}", .{@errorName(err)});
    }

    var coordinator = gpu_coordinator.GPUCoordinator.init(std.heap.page_allocator, 1, 0, 0, null) catch |err| {
        fail("single-GPU coordinator init failed: {s}", .{@errorName(err)});
    };
    defer coordinator.deinit();

    if (coordinator.mode != .single_gpu) fail("world_size=1 did not select single_gpu mode", .{});
    if (coordinator.ncclInitialized()) fail("world_size=1 initialized NCCL communicator", .{});

    const count: usize = 8;
    var host: [count]f32 = undefined;
    for (&host, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i + 1));

    const dev_a = try coordinator.allocDeviceMemory(count * @sizeOf(f32));
    defer coordinator.freeDeviceMemory(dev_a);
    try coordinator.copyHostToDevice(dev_a, &host, count * @sizeOf(f32));
    try coordinator.allReduceFloat32Avg(dev_a, dev_a, count);
    try coordinator.synchronize();
    var back: [count]f32 = undefined;
    try coordinator.copyDeviceToHost(&back, dev_a, count * @sizeOf(f32));
    for (back, 0..) |v, i| {
        if (@abs(v - host[i]) > 1e-5) fail("single-rank allReduceAvg corrupted buffer at {d}: {d} != {d}", .{ i, v, host[i] });
    }

    const dev_b = try coordinator.allocDeviceMemory(count * @sizeOf(f32));
    defer coordinator.freeDeviceMemory(dev_b);
    try coordinator.allGatherFloat32(dev_a, dev_b, count);
    try coordinator.allReduceFloat32(dev_a, dev_b, count);
    try coordinator.synchronize();
    try coordinator.copyDeviceToHost(&back, dev_b, count * @sizeOf(f32));
    for (back, 0..) |v, i| {
        if (@abs(v - host[i]) > 1e-5) fail("single-rank out-of-place collective mismatch at {d}: {d} != {d}", .{ i, v, host[i] });
    }

    try coordinator.reduceScatterFloat32(dev_a, dev_b, count);
    try coordinator.broadcastFloat32(dev_b, count, 0);
    try coordinator.synchronize();
    try coordinator.copyDeviceToHost(&back, dev_b, count * @sizeOf(f32));
    for (back, 0..) |v, i| {
        if (@abs(v - host[i]) > 1e-5) fail("single-rank reduceScatter/broadcast mismatch at {d}: {d} != {d}", .{ i, v, host[i] });
    }

    try coordinator.barrier();

    if (gpu_coordinator.takePendingCudaError()) |pending| {
        fail("pending cuda error after single-rank collectives: {s} ({s})", .{ pending.name, pending.description });
    }

    std.debug.print(
        "GRAPH_GPU_TEST_COORDINATOR mode={s} nccl_initialized={} device={d}\n",
        .{ @tagName(coordinator.mode), coordinator.ncclInitialized(), coordinator.device_id },
    );
    stageOk("coordinator_single_gpu");
    _ = nccl;
}

fn runEncodeChecks(allocator: std.mem.Allocator, runtime: *Runtime, n: usize) !void {
    const hashes = try makeHashes(allocator, n);
    defer allocator.free(hashes);

    var diagnostics: graph_encode.GraphDiagnostics = undefined;
    var result = graph_encode.encodeGraphBatch(@ptrCast(runtime.ctx), hashes, 0, &diagnostics) catch |err| {
        fail("encodeGraphBatch failed for n={d}: {s} (status={s} futhark=\"{s}\")", .{ n, @errorName(err), diagnostics.status_name, diagnostics.futharkError() });
    };
    defer result.deinit();

    try expectEncodeContract(hashes, &result, &diagnostics);

    std.debug.print(
        "GRAPH_GPU_TEST_CONTRACT nodes={d} edge_slots={d}\n",
        .{ result.nodeCount(), result.edgeSlotCount() },
    );

    var graph = SelfSimilarRelationalGraph.init(allocator) catch |err| fail("graph init failed: {s}", .{@errorName(err)});
    defer graph.deinit();

    const import_stats = graph.bulkImportFromGPU(
        result.hashes,
        result.re_a,
        result.im_a,
        result.re_b,
        result.im_b,
        result.edge_srcs,
        result.edge_tgts,
    ) catch |err| fail("bulkImportFromGPU failed for n={d}: {s}", .{ n, @errorName(err) });

    graph.validateGraphIntegrity() catch |err| fail("integrity validation failed for n={d}: {s}", .{ n, @errorName(err) });

    std.debug.print(
        "GRAPH_GPU_TEST_IMPORT nodes={d} valid_edges={d} sentinel_edges={d}\n",
        .{ import_stats.node_count, import_stats.valid_edge_count, import_stats.sentinel_count },
    );

    var analyzer = chaos.DataFlowAnalyzer.init(allocator);
    defer analyzer.deinit();

    var engine = signal.SignalPropagationEngine.init(allocator, &graph, &analyzer);
    defer engine.deinit();
    engine.propagateStep() catch |err| fail("propagation failed for n={d}: {s}", .{ n, @errorName(err) });
    graph.validateGraphIntegrity() catch |err| fail("post-propagation integrity failed for n={d}: {s}", .{ n, @errorName(err) });
    stageOk(if (n >= BENCH_SAMPLE_COUNT) "propagate_50000" else "propagate_small");

    var rpgu = r_gpu.RelationalGraphProcessingUnit.init(allocator, 4, 4) catch |err| fail("rpgu init failed: {s}", .{@errorName(err)});
    defer rpgu.deinit();
    const dist_stats = rpgu.distributeGraph(&graph) catch |err| fail("distribution failed for n={d}: {s}", .{ n, @errorName(err) });
    if (dist_stats.total_node_count != n) fail("distribution coverage mismatch expected={d} actual={d}", .{ n, dist_stats.total_node_count });
    if (dist_stats.total_local_edge_count + dist_stats.cross_partition_edge_count != graph.edgeCount()) {
        fail("edge conservation violated in distribution", .{});
    }
    var covered: usize = 0;
    var core_iter = rpgu.noc.cores.iterator();
    while (core_iter.next()) |entry| {
        covered += entry.value_ptr.local_graph.?.nodeCount();
    }
    if (covered != n) fail("per-core coverage mismatch expected={d} actual={d}", .{ n, covered });
    std.debug.print(
        "GRAPH_GPU_TEST_DISTRIBUTE cores={d} local_edges={d} cross_edges={d}\n",
        .{ dist_stats.active_core_count, dist_stats.total_local_edge_count, dist_stats.cross_partition_edge_count },
    );
    stageOk(if (n >= BENCH_SAMPLE_COUNT) "distribute_50000" else "distribute_small");
}

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const invalid_arg_result = brk: {
        var diag: graph_encode.GraphDiagnostics = undefined;
        const r = graph_encode.encodeGraphBatch(null, &[_]u64{1}, 0, &diag);
        break :brk r;
    };
    if (invalid_arg_result) |_| {
        fail("encodeGraphBatch accepted null context", .{});
    } else |err| {
        if (err != error.GraphInvalidArgument) fail("null context produced wrong error: {s}", .{@errorName(err)});
    }

    try runCoordinatorChecks(allocator);
    stageOk("negative_input_checks");

    var runtime = Runtime.create() catch |err| {
        fail("futhark cuda context creation failed: {s}", .{@errorName(err)});
    };
    defer runtime.destroy();
    stageOk("cuda_context");

    try runEncodeChecks(allocator, &runtime, 1);
    stageOk("encode_size_1");

    try runEncodeChecks(allocator, &runtime, BENCH_SAMPLE_COUNT);
    stageOk("encode_size_50000");

    if (gpu_coordinator.takePendingCudaError()) |pending| {
        fail("pending cuda error at end of run: {s} ({s})", .{ pending.name, pending.description });
    }

    std.debug.print("GRAPH_GPU_TEST PASS\n", .{});
}
