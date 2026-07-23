const std = @import("std");

pub const EDGE_SLOTS_PER_NODE: usize = 3;
pub const SENTINEL_EDGE_INDEX: i64 = -1;
pub const NODE_ID_HEX_LENGTH: usize = 16;

pub const GraphImportError = error{
    EmptyGraphImport,
    InvalidDimensions,
    EdgeSlotBankLengthMismatch,
    EdgeSlotCountOverflow,
    NonFiniteQubitComponent,
    NonPositiveMagnitude,
    NonFiniteNormalizedQubit,
    DuplicateNodeHash,
    NodeAlreadyExists,
    MismatchedSentinelPair,
    EdgeIndexOutOfRange,
    SelfEdge,
    EdgeRuleMismatch,
    OutOfMemory,
};

pub const EdgeSlotStats = struct {
    node_count: usize,
    edge_slot_count: usize,
    valid_edge_count: usize,
    sentinel_count: usize,
};

pub const ExpectedEndpoints = struct {
    source: i64,
    target: i64,
    is_sentinel: bool,
};

pub fn edgeSlotCount(node_count: usize) GraphImportError!usize {
    return std.math.mul(usize, node_count, EDGE_SLOTS_PER_NODE) catch {
        return GraphImportError.EdgeSlotCountOverflow;
    };
}

pub fn expectedValidEdgeCount(node_count: usize) GraphImportError!usize {
    if (node_count == 0) return 0;
    if (node_count <= EDGE_SLOTS_PER_NODE) {
        return node_count * (node_count - 1) / 2;
    }
    const slots = try edgeSlotCount(node_count);
    return slots - 6;
}

fn cappedValidEdgeCount(node_count: usize) usize {
    if (node_count == 0) return 0;
    if (node_count <= EDGE_SLOTS_PER_NODE) {
        return node_count * (node_count - 1) / 2;
    }
    const slots = std.math.mul(usize, node_count, EDGE_SLOTS_PER_NODE) catch return std.math.maxInt(usize);
    return slots - 6;
}

pub fn expectedSlotEndpoints(slot_index: usize) GraphImportError!ExpectedEndpoints {
    const node_i = slot_index / EDGE_SLOTS_PER_NODE;
    const pred_k = slot_index % EDGE_SLOTS_PER_NODE;
    if (node_i > pred_k) {
        const src_i64 = std.math.cast(i64, node_i) orelse return GraphImportError.EdgeIndexOutOfRange;
        const tgt_i64 = std.math.cast(i64, node_i - pred_k - 1) orelse return GraphImportError.EdgeIndexOutOfRange;
        return .{ .source = src_i64, .target = tgt_i64, .is_sentinel = false };
    }
    return .{ .source = SENTINEL_EDGE_INDEX, .target = SENTINEL_EDGE_INDEX, .is_sentinel = true };
}

pub fn validateEdgeSlot(slot_index: usize, source: i64, target: i64, node_count: usize) GraphImportError!bool {
    const expected = try expectedSlotEndpoints(slot_index);
    const source_negative = source < 0;
    const target_negative = target < 0;
    if (source_negative != target_negative) {
        return GraphImportError.MismatchedSentinelPair;
    }
    if (source_negative) {
        if (!expected.is_sentinel) {
            return GraphImportError.EdgeRuleMismatch;
        }
        if (source != SENTINEL_EDGE_INDEX or target != SENTINEL_EDGE_INDEX) {
            return GraphImportError.EdgeIndexOutOfRange;
        }
        return false;
    }
    const src_usize: usize = @intCast(source);
    const tgt_usize: usize = @intCast(target);
    if (src_usize >= node_count or tgt_usize >= node_count) {
        return GraphImportError.EdgeIndexOutOfRange;
    }
    if (src_usize == tgt_usize) {
        return GraphImportError.SelfEdge;
    }
    if (expected.is_sentinel or expected.source != source or expected.target != target) {
        return GraphImportError.EdgeRuleMismatch;
    }
    return true;
}

pub fn validateEdgeSlotBank(
    edge_srcs: []const i64,
    edge_tgts: []const i64,
    node_count: usize,
) GraphImportError!EdgeSlotStats {
    const slots = try edgeSlotCount(node_count);
    if (edge_srcs.len != slots or edge_tgts.len != slots) {
        return GraphImportError.EdgeSlotBankLengthMismatch;
    }
    var valid: usize = 0;
    var sentinels: usize = 0;
    for (edge_srcs, edge_tgts, 0..) |src, tgt, slot_index| {
        const is_valid = try validateEdgeSlot(slot_index, src, tgt, node_count);
        if (is_valid) {
            valid += 1;
        } else {
            sentinels += 1;
        }
    }
    const expected_valid = cappedValidEdgeCount(node_count);
    if (valid != expected_valid) {
        return GraphImportError.EdgeRuleMismatch;
    }
    return .{
        .node_count = node_count,
        .edge_slot_count = slots,
        .valid_edge_count = valid,
        .sentinel_count = sentinels,
    };
}

pub fn validateQubitComponents(
    re_a: []const f32,
    im_a: []const f32,
    re_b: []const f32,
    im_b: []const f32,
) GraphImportError!void {
    if (re_a.len == 0) return GraphImportError.EmptyGraphImport;
    if (im_a.len != re_a.len or re_b.len != re_a.len or im_b.len != re_a.len) {
        return GraphImportError.InvalidDimensions;
    }
    for (re_a, im_a, re_b, im_b) |ra, ia, rb, ib| {
        if (!std.math.isFinite(ra) or !std.math.isFinite(ia) or
            !std.math.isFinite(rb) or !std.math.isFinite(ib))
        {
            return GraphImportError.NonFiniteQubitComponent;
        }
        const ra64: f64 = ra;
        const ia64: f64 = ia;
        const rb64: f64 = rb;
        const ib64: f64 = ib;
        const magnitude_sq = ra64 * ra64 + ia64 * ia64 + rb64 * rb64 + ib64 * ib64;
        if (!std.math.isFinite(magnitude_sq) or magnitude_sq <= 0.0) {
            return GraphImportError.NonPositiveMagnitude;
        }
        const inv_mag = 1.0 / @sqrt(magnitude_sq);
        if (!std.math.isFinite(inv_mag)) {
            return GraphImportError.NonFiniteNormalizedQubit;
        }
        const nra = ra64 * inv_mag;
        const nia = ia64 * inv_mag;
        const nrb = rb64 * inv_mag;
        const nib = ib64 * inv_mag;
        if (!std.math.isFinite(nra) or !std.math.isFinite(nia) or
            !std.math.isFinite(nrb) or !std.math.isFinite(nib))
        {
            return GraphImportError.NonFiniteNormalizedQubit;
        }
    }
}

pub fn generateNodeIds(hashes: []const u64, id_bufs: [][NODE_ID_HEX_LENGTH]u8) GraphImportError!void {
    if (hashes.len == 0) return GraphImportError.EmptyGraphImport;
    if (id_bufs.len != hashes.len) return GraphImportError.InvalidDimensions;
    for (hashes, 0..) |hash, i| {
        const written = std.fmt.bufPrint(&id_bufs[i], "{x:0>16}", .{hash}) catch {
            return GraphImportError.InvalidDimensions;
        };
        if (written.len != NODE_ID_HEX_LENGTH) return GraphImportError.InvalidDimensions;
        var j: usize = 0;
        while (j < i) : (j += 1) {
            if (std.mem.eql(u8, id_bufs[j][0..], id_bufs[i][0..])) {
                return GraphImportError.DuplicateNodeHash;
            }
        }
    }
}

pub fn generateNodeIdsHashed(
    hashes: []const u64,
    id_bufs: [][NODE_ID_HEX_LENGTH]u8,
    allocator: std.mem.Allocator,
) GraphImportError!void {
    if (hashes.len == 0) return GraphImportError.EmptyGraphImport;
    if (id_bufs.len != hashes.len) return GraphImportError.InvalidDimensions;
    var seen = std.StringHashMap(void).init(allocator);
    defer {
        var iter = seen.iterator();
        while (iter.next()) |entry| {
            allocator.free(entry.key_ptr.*);
        }
        seen.deinit();
    }
    try seen.ensureTotalCapacity(@intCast(hashes.len));
    for (hashes, 0..) |hash, i| {
        const written = std.fmt.bufPrint(&id_bufs[i], "{x:0>16}", .{hash}) catch {
            return GraphImportError.InvalidDimensions;
        };
        if (written.len != NODE_ID_HEX_LENGTH) return GraphImportError.InvalidDimensions;
        const gop = seen.getOrPut(&id_bufs[i]) catch {
            return GraphImportError.OutOfMemory;
        };
        if (gop.found_existing) {
            return GraphImportError.DuplicateNodeHash;
        }
        const owned = allocator.dupe(u8, &id_bufs[i]) catch {
            _ = seen.remove(&id_bufs[i]);
            return GraphImportError.OutOfMemory;
        };
        gop.key_ptr.* = owned;
    }
}

pub fn validateGpuGraphOutput(
    hashes: []const u64,
    re_a: []const f32,
    im_a: []const f32,
    re_b: []const f32,
    im_b: []const f32,
    edge_srcs: []const i64,
    edge_tgts: []const i64,
) GraphImportError!EdgeSlotStats {
    const node_count = hashes.len;
    if (node_count == 0) return GraphImportError.EmptyGraphImport;
    if (re_a.len != node_count or im_a.len != node_count or
        re_b.len != node_count or im_b.len != node_count)
    {
        return GraphImportError.InvalidDimensions;
    }
    try validateQubitComponents(re_a, im_a, re_b, im_b);
    return validateEdgeSlotBank(edge_srcs, edge_tgts, node_count);
}

test "edge slot contract for small sizes" {
    const testing = std.testing;

    try testing.expectEqual(@as(usize, 0), try edgeSlotCount(0));
    try testing.expectEqual(@as(usize, 3), try edgeSlotCount(1));
    try testing.expectEqual(@as(usize, 150000), try edgeSlotCount(50000));

    try testing.expectEqual(@as(usize, 0), expectedValidEdgeCount(0));
    try testing.expectEqual(@as(usize, 0), expectedValidEdgeCount(1));
    try testing.expectEqual(@as(usize, 1), expectedValidEdgeCount(2));
    try testing.expectEqual(@as(usize, 3), expectedValidEdgeCount(3));
    try testing.expectEqual(@as(usize, 6), expectedValidEdgeCount(4));
    try testing.expectEqual(@as(usize, 149994), expectedValidEdgeCount(50000));

    try testing.expectEqual(@as(usize, 0), cappedValidEdgeCount(1));
    try testing.expectEqual(@as(usize, 1), cappedValidEdgeCount(2));
    try testing.expectEqual(@as(usize, 3), cappedValidEdgeCount(3));
    try testing.expectEqual(@as(usize, 6), cappedValidEdgeCount(4));
    try testing.expectEqual(@as(usize, 149994), cappedValidEdgeCount(50000));
}

test "expected slot endpoints follow the futhark tabulate rule" {
    const testing = std.testing;

    const s0 = try expectedSlotEndpoints(0);
    try testing.expect(s0.is_sentinel);
    try testing.expectEqual(SENTINEL_EDGE_INDEX, s0.source);
    try testing.expectEqual(SENTINEL_EDGE_INDEX, s0.target);

    const s3 = try expectedSlotEndpoints(3);
    try testing.expect(!s3.is_sentinel);
    try testing.expectEqual(@as(i64, 1), s3.source);
    try testing.expectEqual(@as(i64, 0), s3.target);

    const s4 = try expectedSlotEndpoints(4);
    try testing.expect(s4.is_sentinel);

    const s7 = try expectedSlotEndpoints(7);
    try testing.expect(!s7.is_sentinel);
    try testing.expectEqual(@as(i64, 2), s7.source);
    try testing.expectEqual(@as(i64, 0), s7.target);

    const s9 = try expectedSlotEndpoints(9);
    try testing.expect(!s9.is_sentinel);
    try testing.expectEqual(@as(i64, 3), s9.source);
    try testing.expectEqual(@as(i64, 2), s9.target);
}

test "edge slot bank validation accepts exact futhark rule output" {
    const testing = std.testing;
    const allocator = testing.allocator;

    const n: usize = 7;
    const slots = try edgeSlotCount(n);
    const srcs = try allocator.alloc(i64, slots);
    defer allocator.free(srcs);
    const tgts = try allocator.alloc(i64, slots);
    defer allocator.free(tgts);

    for (0..slots) |i| {
        const ep = try expectedSlotEndpoints(i);
        srcs[i] = ep.source;
        tgts[i] = ep.target;
    }

    const stats = try validateEdgeSlotBank(srcs, tgts, n);
    try testing.expectEqual(n, stats.node_count);
    try testing.expectEqual(slots, stats.edge_slot_count);
    try testing.expectEqual(cappedValidEdgeCount(n), stats.valid_edge_count);
    try testing.expectEqual(slots - cappedValidEdgeCount(n), stats.sentinel_count);
}

test "edge slot bank validation rejects malformed banks" {
    const testing = std.testing;
    const allocator = testing.allocator;

    const n: usize = 5;
    const slots = try edgeSlotCount(n);
    const srcs = try allocator.alloc(i64, slots);
    defer allocator.free(srcs);
    const tgts = try allocator.alloc(i64, slots);
    defer allocator.free(tgts);

    for (0..slots) |i| {
        const ep = try expectedSlotEndpoints(i);
        srcs[i] = ep.source;
        tgts[i] = ep.target;
    }

    try testing.expectError(
        GraphImportError.EdgeSlotBankLengthMismatch,
        validateEdgeSlotBank(srcs[0 .. slots - 1], tgts, n),
    );

    {
        const saved = tgts[0];
        tgts[0] = 0;
        try testing.expectError(
            GraphImportError.MismatchedSentinelPair,
            validateEdgeSlotBank(srcs, tgts, n),
        );
        tgts[0] = saved;
    }

    {
        const saved_src = srcs[3];
        srcs[3] = 7;
        try testing.expectError(
            GraphImportError.EdgeIndexOutOfRange,
            validateEdgeSlotBank(srcs, tgts, n),
        );
        srcs[3] = saved_src;
    }
}

test "qubit component validation" {
    const testing = std.testing;

    const re_a = [_]f32{ 1.0, 0.0 };
    const im_a = [_]f32{ 0.0, 1.0 };
    const re_b = [_]f32{ 0.0, 0.5 };
    const im_b = [_]f32{ 0.0, -0.5 };
    try validateQubitComponents(&re_a, &im_a, &re_b, &im_b);

    const bad_nan = [_]f32{ std.math.nan(f32), 0.0 };
    try testing.expectError(
        GraphImportError.NonFiniteQubitComponent,
        validateQubitComponents(&bad_nan, &im_a, &re_b, &im_b),
    );

    const bad_inf = [_]f32{ std.math.inf(f32), 0.0 };
    try testing.expectError(
        GraphImportError.NonFiniteQubitComponent,
        validateQubitComponents(&bad_inf, &im_a, &re_b, &im_b),
    );

    const zero = [_]f32{ 0.0, 0.0 };
    try testing.expectError(
        GraphImportError.NonPositiveMagnitude,
        validateQubitComponents(&zero, &zero, &zero, &zero),
    );

    const short = [_]f32{1.0};
    try testing.expectError(
        GraphImportError.InvalidDimensions,
        validateQubitComponents(&re_a, &short, &re_b, &im_b),
    );
}

test "node id generation and duplicate detection" {
    const testing = std.testing;
    const allocator = testing.allocator;

    const hashes = [_]u64{ 0x1234, 0xabcd, 0x0 };
    var ids: [3][NODE_ID_HEX_LENGTH]u8 = undefined;
    try generateNodeIdsHashed(&hashes, &ids, allocator);

    try testing.expectEqualStrings("0000000000001234", ids[0][0..]);
    try testing.expectEqualStrings("000000000000abcd", ids[1][0..]);
    try testing.expectEqualStrings("0000000000000000", ids[2][0..]);

    const dup_hashes = [_]u64{ 0x9, 0x9 };
    var dup_ids: [2][NODE_ID_HEX_LENGTH]u8 = undefined;
    try testing.expectError(
        GraphImportError.DuplicateNodeHash,
        generateNodeIdsHashed(&dup_hashes, &dup_ids, allocator),
    );
}

test "full gpu output validation" {
    const testing = std.testing;
    const allocator = testing.allocator;

    const n: usize = 4;
    const slots = try edgeSlotCount(n);
    const hashes = try allocator.alloc(u64, n);
    defer allocator.free(hashes);
    const re_a = try allocator.alloc(f32, n);
    defer allocator.free(re_a);
    const im_a = try allocator.alloc(f32, n);
    defer allocator.free(im_a);
    const re_b = try allocator.alloc(f32, n);
    defer allocator.free(re_b);
    const im_b = try allocator.alloc(f32, n);
    defer allocator.free(im_b);
    const srcs = try allocator.alloc(i64, slots);
    defer allocator.free(srcs);
    const tgts = try allocator.alloc(i64, slots);
    defer allocator.free(tgts);

    for (0..n) |i| {
        hashes[i] = @as(u64, i) *% 0x9E3779B97F4A7C15;
        re_a[i] = 0.5;
        im_a[i] = 0.5;
        re_b[i] = 0.5;
        im_b[i] = 0.5;
    }
    for (0..slots) |i| {
        const ep = try expectedSlotEndpoints(i);
        srcs[i] = ep.source;
        tgts[i] = ep.target;
    }

    const stats = try validateGpuGraphOutput(hashes, re_a, im_a, re_b, im_b, srcs, tgts);
    try testing.expectEqual(@as(usize, 6), stats.valid_edge_count);
    try testing.expectEqual(@as(usize, 6), stats.sentinel_count);
}
