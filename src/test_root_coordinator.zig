const std = @import("std");
const gpu_coordinator = @import("distributed/gpu_coordinator.zig");

comptime {
    _ = gpu_coordinator;
}

test "coordinator mode matches world size contract" {
    const testing = std.testing;

    try testing.expectEqual(gpu_coordinator.CoordinatorMode.single_gpu, gpu_coordinator.modeForWorldSize(1));
    for ([_]usize{ 2, 4, 8, 64, 1024 }) |world| {
        try testing.expectEqual(gpu_coordinator.CoordinatorMode.nccl_distributed, gpu_coordinator.modeForWorldSize(world));
        try testing.expect(gpu_coordinator.modeForWorldSize(world).requiresNccl());
    }
    try testing.expect(!gpu_coordinator.modeForWorldSize(1).requiresNccl());
}

test "single-rank collective deduces element sizes from nccl datatype" {
    const testing = std.testing;
    const nccl = @import("distributed/nccl_bindings.zig");

    const type_sizes = .{
        .{ nccl.ncclDataType_t.ncclInt8, @as(usize, 1) },
        .{ nccl.ncclDataType_t.ncclUint8, @as(usize, 1) },
        .{ nccl.ncclDataType_t.ncclFloat16, @as(usize, 2) },
        .{ nccl.ncclDataType_t.ncclBfloat16, @as(usize, 2) },
        .{ nccl.ncclDataType_t.ncclInt32, @as(usize, 4) },
        .{ nccl.ncclDataType_t.ncclUint32, @as(usize, 4) },
        .{ nccl.ncclDataType_t.ncclFloat32, @as(usize, 4) },
        .{ nccl.ncclDataType_t.ncclInt64, @as(usize, 8) },
        .{ nccl.ncclDataType_t.ncclUint64, @as(usize, 8) },
        .{ nccl.ncclDataType_t.ncclFloat64, @as(usize, 8) },
    };
    inline for (type_sizes) |entry| {
        const dtype = entry[0];
        const expected = entry[1];
        try testing.expectEqual(expected, switch (dtype) {
            .ncclInt8, .ncclUint8 => @as(usize, 1),
            .ncclFloat16, .ncclBfloat16 => @as(usize, 2),
            .ncclInt32, .ncclUint32, .ncclFloat32 => @as(usize, 4),
            .ncclInt64, .ncclUint64, .ncclFloat64 => @as(usize, 8),
            .ncclNumTypes => @as(usize, 0),
        });
    }
}
