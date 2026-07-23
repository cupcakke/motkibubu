const std = @import("std");

const Exit = enum(u8) {
    ok = 0,
    invalid_args = 2,
    version_mismatch = 3,
    backend_failed = 4,
    output_missing = 5,
    header_check_failed = 6,
    manifest_failed = 7,
    internal = 8,
};

const MAX_VERSION_CAPTURE: usize = 64 * 1024;
const MAX_HEADER_SIZE: usize = 16 * 1024 * 1024;
const MAX_SOURCE_SIZE: usize = 1 << 31;
const MAX_INPUT_SIZE: usize = 64 * 1024 * 1024;

const Options = struct {
    binary: []const u8,
    expect_version: []const u8,
    backend: []const u8,
    input: []const u8,
    output_dir: []const u8,
    name: []const u8,
    pkg_sync: bool,
    entries: std.ArrayList([]const u8),
};

fn report(comptime fmt: []const u8, args: anytype) void {
    std.debug.print("futhark_gen: " ++ fmt ++ "\n", args);
}

fn failExit(comptime exit: Exit, comptime fmt: []const u8, args: anytype) u8 {
    report("error: " ++ fmt, args);
    return @intFromEnum(exit);
}

fn parseArgs(allocator: std.mem.Allocator) !Options {
    var opts = Options{
        .binary = "",
        .expect_version = "",
        .backend = "",
        .input = "",
        .output_dir = "",
        .name = "",
        .pkg_sync = false,
        .entries = std.ArrayList([]const u8).init(allocator),
    };
    errdefer opts.entries.deinit();

    var args = try std.process.argsWithAllocator(allocator);
    defer args.deinit();
    _ = args.skip();

    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--binary")) {
            opts.binary = args.next() orelse return error.MissingValue;
        } else if (std.mem.eql(u8, arg, "--expect-version")) {
            opts.expect_version = args.next() orelse return error.MissingValue;
        } else if (std.mem.eql(u8, arg, "--backend")) {
            opts.backend = args.next() orelse return error.MissingValue;
        } else if (std.mem.eql(u8, arg, "--input")) {
            opts.input = args.next() orelse return error.MissingValue;
        } else if (std.mem.eql(u8, arg, "--output-dir")) {
            opts.output_dir = args.next() orelse return error.MissingValue;
        } else if (std.mem.eql(u8, arg, "--name")) {
            opts.name = args.next() orelse return error.MissingValue;
        } else if (std.mem.eql(u8, arg, "--pkg-sync")) {
            opts.pkg_sync = true;
        } else if (std.mem.eql(u8, arg, "--require-entry")) {
            const entry = args.next() orelse return error.MissingValue;
            try opts.entries.append(entry);
        } else {
            return error.UnknownArgument;
        }
    }

    if (opts.binary.len == 0) return error.MissingBinary;
    if (opts.backend.len == 0) return error.MissingBackend;
    if (opts.input.len == 0) return error.MissingInput;
    if (opts.output_dir.len == 0) return error.MissingOutputDir;
    if (opts.name.len == 0) return error.MissingName;
    if (!std.mem.eql(u8, opts.backend, "c") and
        !std.mem.eql(u8, opts.backend, "cuda") and
        !std.mem.eql(u8, opts.backend, "multicore") and
        !std.mem.eql(u8, opts.backend, "opencl") and
        !std.mem.eql(u8, opts.backend, "hip"))
    {
        return error.UnsupportedBackend;
    }

    return opts;
}

const CommandResult = struct {
    term: std.process.Child.Term,
    stdout: []u8,
    stderr: []u8,
};

fn runCommand(
    allocator: std.mem.Allocator,
    argv: []const []const u8,
    cwd: ?[]const u8,
    capture_limit: usize,
) !CommandResult {
    var child = std.process.Child.init(argv, allocator);
    child.stdin_behavior = .Ignore;
    child.stdout_behavior = .Pipe;
    child.stderr_behavior = .Pipe;
    if (cwd) |dir| child.cwd = dir;

    var stdout_buf: std.ArrayListUnmanaged(u8) = .{};
    var stderr_buf: std.ArrayListUnmanaged(u8) = .{};
    errdefer stdout_buf.deinit(allocator);
    errdefer stderr_buf.deinit(allocator);

    try child.spawn();
    try child.collectOutput(allocator, &stdout_buf, &stderr_buf, capture_limit);
    const term = try child.wait();

    return CommandResult{
        .term = term,
        .stdout = stdout_buf.items,
        .stderr = stderr_buf.items,
    };
}

fn termExitedZero(term: std.process.Child.Term) bool {
    return switch (term) {
        .Exited => |code| code == 0,
        else => false,
    };
}

fn checkVersion(
    allocator: std.mem.Allocator,
    binary: []const u8,
    expect_version: []const u8,
) u8 {
    const result = runCommand(
        allocator,
        &.{ binary, "--version" },
        null,
        MAX_VERSION_CAPTURE,
    ) catch |err| {
        return failExit(.version_mismatch, "cannot execute '{s} --version': {s}", .{ binary, @errorName(err) });
    };

    if (!termExitedZero(result.term)) {
        return failExit(.version_mismatch, "'{s} --version' did not exit successfully", .{binary});
    }

    const line_end = std.mem.indexOfScalar(u8, result.stdout, '\n') orelse result.stdout.len;
    const first_line = result.stdout[0..line_end];
    var tokens = std.mem.tokenizeAny(u8, first_line, " \t\r");
    const tool_name = tokens.next() orelse "";
    const tool_version = tokens.next() orelse "";

    if (!std.mem.eql(u8, tool_name, "Futhark")) {
        return failExit(.version_mismatch, "'{s} --version' does not identify as Futhark: '{s}'", .{ binary, result.stdout });
    }
    if (expect_version.len > 0 and !std.mem.eql(u8, tool_version, expect_version)) {
        return failExit(
            .version_mismatch,
            "futhark version mismatch: required {s}, found {s}. Install the pinned toolchain with scripts/fetch_futhark.py",
            .{ expect_version, tool_version },
        );
    }
    report("toolchain check ok: Futhark {s} ({s})", .{ tool_version, binary });
    return @intFromEnum(Exit.ok);
}

fn pkgSync(allocator: std.mem.Allocator, binary: []const u8, input_path: []const u8) u8 {
    const input_dir = std.fs.path.dirname(input_path) orelse ".";
    const pkg_file_path = std.fs.path.join(allocator, &.{ input_dir, "futhark.pkg" }) catch {
        return @intFromEnum(Exit.internal);
    };
    std.fs.cwd().access(pkg_file_path, .{}) catch {
        return @intFromEnum(Exit.ok);
    };

    const result = runCommand(
        allocator,
        &.{ binary, "pkg", "sync" },
        input_dir,
        MAX_VERSION_CAPTURE,
    ) catch |err| {
        return failExit(.backend_failed, "cannot run 'futhark pkg sync': {s}", .{@errorName(err)});
    };

    if (!termExitedZero(result.term)) {
        std.debug.print("{s}", .{result.stderr});
        return failExit(.backend_failed, "'futhark pkg sync' failed in '{s}'", .{input_dir});
    }
    report("package sync ok in {s}", .{input_dir});
    return @intFromEnum(Exit.ok);
}

fn sha256Hex(
    allocator: std.mem.Allocator,
    path: []const u8,
    limit: usize,
    out: *[64]u8,
) !void {
    const data = try std.fs.cwd().readFileAlloc(allocator, path, limit);
    defer allocator.free(data);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(data, &digest, .{});
    const hex_digits = "0123456789abcdef";
    for (digest, 0..) |byte, i| {
        out[i * 2] = hex_digits[byte >> 4];
        out[i * 2 + 1] = hex_digits[byte & 0x0f];
    }
}

fn checkHeaderEntries(
    allocator: std.mem.Allocator,
    header_text: []const u8,
    entries: []const []const u8,
) !void {
    for (entries) |entry| {
        const needle = try std.fmt.allocPrint(allocator, "futhark_entry_{s}", .{entry});
        defer allocator.free(needle);
        if (std.mem.indexOf(u8, header_text, needle) == null) {
            return error.MissingEntryPoint;
        }
    }
}

fn writeManifest(
    allocator: std.mem.Allocator,
    manifest_path: []const u8,
    opts: *const Options,
    input_hash: *const [64]u8,
    header_name: []const u8,
    header_hash: *const [64]u8,
    source_name: []const u8,
    source_hash: *const [64]u8,
) !void {
    var buf = std.ArrayList(u8).init(allocator);
    defer buf.deinit();
    const writer = buf.writer();
    try writer.print(
        "{{\"name\":\"{s}\",\"futhark_version\":\"{s}\",\"backend\":\"{s}\",\"input\":\"{s}\",\"input_sha256\":\"{s}\",\"header\":\"{s}\",\"header_sha256\":\"{s}\",\"source\":\"{s}\",\"source_sha256\":\"{s}\",\"required_entries\":[",
        .{
            opts.name,
            opts.expect_version,
            opts.backend,
            opts.input,
            input_hash.*,
            header_name,
            header_hash.*,
            source_name,
            source_hash.*,
        },
    );
    for (opts.entries.items, 0..) |entry, i| {
        try writer.print("{s}\"{s}\"", .{ if (i == 0) "" else ",", entry });
    }
    try writer.writeAll("]}");
    try std.fs.cwd().writeFile(.{ .sub_path = manifest_path, .data = buf.items });
}

pub fn main() u8 {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    const opts = parseArgs(allocator) catch |err| {
        return failExit(.invalid_args, "{s}", .{@errorName(err)});
    };

    const version_status = checkVersion(allocator, opts.binary, opts.expect_version);
    if (version_status != @intFromEnum(Exit.ok)) return version_status;

    if (opts.pkg_sync) {
        const sync_status = pkgSync(allocator, opts.binary, opts.input);
        if (sync_status != @intFromEnum(Exit.ok)) return sync_status;
    }

    std.fs.cwd().makePath(opts.output_dir) catch |err| {
        return failExit(.internal, "cannot create output directory '{s}': {s}", .{ opts.output_dir, @errorName(err) });
    };

    const abs_out_dir = std.fs.cwd().realpathAlloc(allocator, opts.output_dir) catch |err| {
        return failExit(.internal, "cannot resolve output directory '{s}': {s}", .{ opts.output_dir, @errorName(err) });
    };

    const out_base = std.fs.path.join(allocator, &.{ abs_out_dir, opts.name }) catch {
        return @intFromEnum(Exit.internal);
    };

    const gen_result = runCommand(
        allocator,
        &.{ opts.binary, opts.backend, "--library", opts.input, "-o", out_base },
        null,
        MAX_VERSION_CAPTURE,
    ) catch |err| {
        return failExit(.backend_failed, "cannot execute futhark: {s}", .{@errorName(err)});
    };

    if (!termExitedZero(gen_result.term)) {
        std.debug.print("{s}", .{gen_result.stderr});
        return failExit(.backend_failed, "futhark {s} --library failed for {s}", .{ opts.backend, opts.input });
    }

    const header_path = std.fmt.allocPrint(allocator, "{s}.h", .{out_base}) catch {
        return @intFromEnum(Exit.internal);
    };
    const source_path = std.fmt.allocPrint(allocator, "{s}.c", .{out_base}) catch {
        return @intFromEnum(Exit.internal);
    };
    const manifest_path = std.fmt.allocPrint(allocator, "{s}.manifest.json", .{out_base}) catch {
        return @intFromEnum(Exit.internal);
    };

    const header_text = std.fs.cwd().readFileAlloc(allocator, header_path, MAX_HEADER_SIZE) catch {
        return failExit(.output_missing, "generated header missing after successful run: {s}", .{header_path});
    };
    if (header_text.len == 0) {
        return failExit(.output_missing, "generated header is empty: {s}", .{header_path});
    }

    const source_stat = std.fs.cwd().statFile(source_path) catch {
        return failExit(.output_missing, "generated source missing after successful run: {s}", .{source_path});
    };
    if (source_stat.size == 0) {
        return failExit(.output_missing, "generated source is empty: {s}", .{source_path});
    }

    checkHeaderEntries(allocator, header_text, opts.entries.items) catch {
        return failExit(.header_check_failed, "generated header {s} does not contain all required entry points", .{header_path});
    };

    var header_hash: [64]u8 = undefined;
    var source_hash: [64]u8 = undefined;
    var input_hash: [64]u8 = undefined;
    sha256Hex(allocator, header_path, MAX_HEADER_SIZE, &header_hash) catch {
        return failExit(.manifest_failed, "cannot hash header {s}", .{header_path});
    };
    sha256Hex(allocator, source_path, MAX_SOURCE_SIZE, &source_hash) catch {
        return failExit(.manifest_failed, "cannot hash source {s}", .{source_path});
    };
    sha256Hex(allocator, opts.input, MAX_INPUT_SIZE, &input_hash) catch {
        return failExit(.manifest_failed, "cannot hash input {s}", .{opts.input});
    };

    writeManifest(
        allocator,
        manifest_path,
        &opts,
        &input_hash,
        std.fs.path.basename(header_path),
        &header_hash,
        std.fs.path.basename(source_path),
        &source_hash,
    ) catch {
        return failExit(.manifest_failed, "cannot write manifest {s}", .{manifest_path});
    };

    report(
        "generated {s} ({s} backend) header_sha256={s} entries={d}",
        .{ opts.name, opts.backend, header_hash, opts.entries.items.len },
    );
    return @intFromEnum(Exit.ok);
}
