const std = @import("std");
const graph_encode = @import("../hw/accel/graph_encode.zig");

pub const GraphStageId = enum {
    sample_hashing,
    accel_context_validation,
    futhark_input_creation,
    futhark_entry_invocation,
    futhark_synchronization,
    futhark_output_validation_hashes,
    futhark_output_validation_re_a,
    futhark_output_validation_im_a,
    futhark_output_validation_re_b,
    futhark_output_validation_im_b,
    futhark_output_validation_edge_srcs,
    futhark_output_validation_edge_tgts,
    output_shape_validation,
    futhark_host_buffer_allocation,
    futhark_download_hashes,
    futhark_download_re_a,
    futhark_download_im_a,
    futhark_download_re_b,
    futhark_download_im_b,
    futhark_download_edge_srcs,
    futhark_download_edge_tgts,
    graph_import,
    graph_integrity_validation,
    signal_propagation,
    relational_graph_distribution,
    graph_commit,
    distributed_synchronization,

    pub fn name(self: GraphStageId) []const u8 {
        return @tagName(self);
    }
};

pub fn stageForEncodeError(err: graph_encode.GraphEncodeError) GraphStageId {
    return switch (err) {
        error.GraphInvalidArgument,
        error.GraphLengthOverflow,
        error.GraphByteCountOverflow,
        => .futhark_input_creation,
        error.GraphInputArrayCreationFailed => .futhark_input_creation,
        error.GraphEntryInvocationFailed => .futhark_entry_invocation,
        error.GraphContextSyncFailed => .futhark_synchronization,
        error.GraphNullHashesOutput => .futhark_output_validation_hashes,
        error.GraphNullReAOutput => .futhark_output_validation_re_a,
        error.GraphNullImAOutput => .futhark_output_validation_im_a,
        error.GraphNullReBOutput => .futhark_output_validation_re_b,
        error.GraphNullImBOutput => .futhark_output_validation_im_b,
        error.GraphNullEdgeSrcsOutput => .futhark_output_validation_edge_srcs,
        error.GraphNullEdgeTgtsOutput => .futhark_output_validation_edge_tgts,
        error.GraphHashesShapeMismatch,
        error.GraphReAShapeMismatch,
        error.GraphImAShapeMismatch,
        error.GraphReBShapeMismatch,
        error.GraphImBShapeMismatch,
        error.GraphEdgeSrcsShapeMismatch,
        error.GraphEdgeTgtsShapeMismatch,
        => .output_shape_validation,
        error.GraphHostAllocationFailed => .futhark_host_buffer_allocation,
        error.GraphHashesTransferFailed => .futhark_download_hashes,
        error.GraphReATransferFailed => .futhark_download_re_a,
        error.GraphImATransferFailed => .futhark_download_im_a,
        error.GraphReBTransferFailed => .futhark_download_re_b,
        error.GraphImBTransferFailed => .futhark_download_im_b,
        error.GraphEdgeSrcsTransferFailed => .futhark_download_edge_srcs,
        error.GraphEdgeTgtsTransferFailed => .futhark_download_edge_tgts,
        error.GraphRuntimeError => .futhark_entry_invocation,
        error.GraphUnknownStatus => .futhark_entry_invocation,
    };
}

pub const StageRecord = struct {
    began: bool = false,
    completed: bool = false,
    duration_ns: u64 = 0,
    failure_error: ?anyerror = null,
};

pub const GraphStageTracker = struct {
    rank: usize,
    world_size: usize,
    local_rank: usize,
    cuda_device: i32,
    nccl_initialized: bool,
    sample_count: usize,
    first_failed_stage: ?GraphStageId,
    first_error: ?anyerror,
    encode_diagnostics: ?graph_encode.GraphDiagnostics,
    records: std.EnumArray(GraphStageId, StageRecord),

    pub fn init(
        rank: usize,
        world_size: usize,
        local_rank: usize,
        cuda_device: i32,
        nccl_initialized: bool,
        sample_count: usize,
    ) GraphStageTracker {
        return GraphStageTracker{
            .rank = rank,
            .world_size = world_size,
            .local_rank = local_rank,
            .cuda_device = cuda_device,
            .nccl_initialized = nccl_initialized,
            .sample_count = sample_count,
            .first_failed_stage = null,
            .first_error = null,
            .encode_diagnostics = null,
            .records = std.EnumArray(GraphStageId, StageRecord).initFill(.{}),
        };
    }

    pub fn markBegin(self: *GraphStageTracker, stage: GraphStageId) void {
        var record = self.records.getPtr(stage);
        record.began = true;
        std.debug.print(
            "GRAPH_STAGE_BEGIN rank={d} stage={s}\n",
            .{ self.rank, stage.name() },
        );
    }

    pub fn markEnd(self: *GraphStageTracker, stage: GraphStageId, duration_ns: u64) void {
        var record = self.records.getPtr(stage);
        record.completed = true;
        record.duration_ns = duration_ns;
        std.debug.print(
            "GRAPH_STAGE_END rank={d} stage={s} duration_ms={d:.3}\n",
            .{ self.rank, stage.name(), @as(f64, @floatFromInt(duration_ns)) / 1.0e6 },
        );
    }

    pub fn recordEncodeDiagnostics(self: *GraphStageTracker, diagnostics: graph_encode.GraphDiagnostics) void {
        self.encode_diagnostics = diagnostics;
    }

    pub fn markFailure(self: *GraphStageTracker, stage: GraphStageId, err: anyerror) void {
        if (self.first_failed_stage == null) {
            self.first_failed_stage = stage;
            self.first_error = err;
            var record = self.records.getPtr(stage);
            record.began = true;
            record.failure_error = err;
            self.printFailureDiagnostics(stage, err);
        }
    }

    pub fn hasFailure(self: *const GraphStageTracker) bool {
        return self.first_failed_stage != null;
    }

    pub fn allCompleted(self: *const GraphStageTracker) bool {
        for (self.records.values) |record| {
            if (!record.completed) return false;
        }
        return true;
    }

    fn printFailureDiagnostics(self: *const GraphStageTracker, stage: GraphStageId, err: anyerror) void {
        std.debug.print(
            "GRAPH_STAGE_FAILURE rank={d} stage={s} error={s} world_size={d} local_rank={d} cuda_device={d} sample_count={d} nccl_initialized={}\n",
            .{
                self.rank,
                stage.name(),
                @errorName(err),
                self.world_size,
                self.local_rank,
                self.cuda_device,
                self.sample_count,
                self.nccl_initialized,
            },
        );
        if (self.encode_diagnostics) |*diag| {
            std.debug.print(
                "GRAPH_DIAGNOSTICS rank={d} status={s} entry_rc={d} sync_rc={d} context_valid={} input_valid={} output_mask=0x{x:0>2} sample_count={d}\n",
                .{
                    self.rank,
                    diag.status_name,
                    diag.entry_returncode,
                    diag.sync_returncode,
                    diag.context_valid,
                    diag.input_valid,
                    diag.output_valid_mask,
                    diag.sample_count,
                },
            );
            var expected_buf: [256]u8 = undefined;
            var actual_buf: [256]u8 = undefined;
            const expected_text = formatShapeList(&expected_buf, &diag.expected_shape);
            const actual_text = formatShapeList(&actual_buf, &diag.actual_shape);
            std.debug.print(
                "GRAPH_SHAPES rank={d} expected={s} actual={s} futhark_error=\"{s}\"\n",
                .{ self.rank, expected_text, actual_text, diag.futharkError() },
            );
        }
        if (@import("gpu_coordinator.zig").takePendingCudaError()) |cuda_err| {
            std.debug.print(
                "GRAPH_CUDA_PENDING_ERROR rank={d} code={d} name={s} description=\"{s}\"\n",
                .{ self.rank, cuda_err.code, cuda_err.name, cuda_err.description },
            );
        }
    }

    pub fn printStageSummary(self: *const GraphStageTracker) void {
        for (self.records.values, 0..) |record, index| {
            if (!record.began) continue;
            const stage: GraphStageId = @enumFromInt(index);
            std.debug.print(
                "GRAPH_STAGE_RECORD rank={d} stage={s} completed={} duration_ms={d:.3}\n",
                .{
                    self.rank,
                    stage.name(),
                    record.completed,
                    @as(f64, @floatFromInt(record.duration_ns)) / 1.0e6,
                },
            );
        }
    }
};

fn formatShapeList(buffer: []u8, shapes: *const [graph_encode.OUTPUT_COUNT]i64) []const u8 {
    var stream = std.io.fixedBufferStream(buffer);
    const writer = stream.writer();
    writer.writeByte('[') catch return stream.getWritten();
    for (shapes, 0..) |value, i| {
        if (i > 0) writer.writeByte(',') catch return stream.getWritten();
        writer.print("{d}", .{value}) catch return stream.getWritten();
    }
    writer.writeByte(']') catch return stream.getWritten();
    return stream.getWritten();
}
