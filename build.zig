const std = @import("std");
const builtin = @import("builtin");

const ReleasePins = struct {
    futhark_version: []const u8,
    futhark_archive: []const u8,
    futhark_url: []const u8,
    futhark_sha256: []const u8,
    zig_version: []const u8,
};

const release_text = @embedFile("scripts/futhark.release");

const release_pins: ReleasePins = blk: {
    @setEvalBranchQuota(64_000);
    var pins = ReleasePins{
        .futhark_version = "",
        .futhark_archive = "",
        .futhark_url = "",
        .futhark_sha256 = "",
        .zig_version = "",
    };
    var lines = std.mem.splitScalar(u8, release_text, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        const eq = std.mem.indexOfScalar(u8, line, '=') orelse continue;
        const key = line[0..eq];
        const value = line[eq + 1 ..];
        if (std.mem.eql(u8, key, "FUTHARK_VERSION")) pins.futhark_version = value;
        if (std.mem.eql(u8, key, "FUTHARK_ARCHIVE")) pins.futhark_archive = value;
        if (std.mem.eql(u8, key, "FUTHARK_URL")) pins.futhark_url = value;
        if (std.mem.eql(u8, key, "FUTHARK_SHA256")) pins.futhark_sha256 = value;
        if (std.mem.eql(u8, key, "ZIG_VERSION")) pins.zig_version = value;
    }
    if (pins.futhark_version.len == 0) @compileError("scripts/futhark.release is missing FUTHARK_VERSION");
    if (pins.zig_version.len == 0) @compileError("scripts/futhark.release is missing ZIG_VERSION");
    break :blk pins;
};

fn resolveFutharkBinary(b: *std.Build) []const u8 {
    if (b.option([]const u8, "futhark-bin", "Path to the pinned Futhark compiler binary")) |path| {
        return path;
    }
    const env_binary: ?[]const u8 = std.process.getEnvVarOwned(b.allocator, "FUTHARK_BINARY") catch |env_err| switch (env_err) {
        error.EnvironmentVariableNotFound, error.InvalidWtf8 => null,
        error.OutOfMemory => @panic("out of memory while resolving FUTHARK_BINARY"),
    };
    if (env_binary) |path| {
        return path;
    }
    if (b.findProgram(&.{"futhark"}, &.{})) |path| {
        return path;
    } else |_| {
        return "futhark";
    }
}

fn generateFutharkLibrary(
    b: *std.Build,
    gen_tool: *std.Build.Step.Compile,
    futhark_binary: []const u8,
    backend: []const u8,
    input_subpath: []const u8,
    name: []const u8,
    require_entries: []const []const u8,
    pkg_sync: bool,
    depends_on: ?*std.Build.Step,
) std.Build.LazyPath {
    const run = b.addRunArtifact(gen_tool);
    run.addArgs(&.{
        "--binary",         futhark_binary,
        "--expect-version", release_pins.futhark_version,
        "--backend",        backend,
        "--name",           name,
        "--input",
    });
    if (depends_on) |dependency| {
        run.step.dependOn(dependency);
    }
    run.addFileArg(b.path(input_subpath));
    if (pkg_sync) {
        run.addArg("--pkg-sync");
    }
    run.addArg("--output-dir");
    const out_dir = run.addOutputDirectoryArg(b.fmt("futhark-gen/{s}-{s}", .{ backend, name }));
    for (require_entries) |entry| {
        run.addArgs(&.{ "--require-entry", entry });
    }
    run.addFileInput(b.path("scripts/futhark.release"));

    const manifest_name = b.fmt("{s}.manifest.json", .{name});
    const header_name = b.fmt("{s}.h", .{name});
    b.getInstallStep().dependOn(&b.addInstallFile(out_dir.path(b, manifest_name), b.fmt("generated/{s}", .{manifest_name})).step);
    b.getInstallStep().dependOn(&b.addInstallFile(out_dir.path(b, header_name), b.fmt("generated/{s}", .{header_name})).step);
    return out_dir;
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    if (!std.mem.eql(u8, builtin.zig_version_string, release_pins.zig_version)) {
        std.debug.print(
            "warning: pinned Zig version is {s}, active compiler is {s}\n",
            .{ release_pins.zig_version, builtin.zig_version_string },
        );
    }

    const gpu_enabled = b.option(bool, "gpu", "Enable GPU/CUDA via Futhark CUDA backend") orelse false;
    const cuda_home = b.option([]const u8, "cuda-home", "CUDA toolkit installation prefix") orelse "/usr/local/cuda";
    const zk_enabled = b.option(bool, "zk", "Compile Circom ZK circuits") orelse false;
    const verify_enabled = b.option(bool, "verify", "Run Lean verification") orelse false;
    const rtl_enabled = b.option(bool, "rtl", "Compile Haskell RTL simulation") orelse false;

    const cpu_build_options = b.addOptions();
    cpu_build_options.addOption(bool, "gpu_acceleration", false);
    cpu_build_options.addOption(bool, "zk_enabled", zk_enabled);
    cpu_build_options.addOption(bool, "verify_enabled", verify_enabled);
    cpu_build_options.addOption(bool, "rtl_enabled", rtl_enabled);

    const gpu_build_options = b.addOptions();
    gpu_build_options.addOption(bool, "gpu_acceleration", gpu_enabled);
    gpu_build_options.addOption(bool, "zk_enabled", zk_enabled);
    gpu_build_options.addOption(bool, "verify_enabled", verify_enabled);
    gpu_build_options.addOption(bool, "rtl_enabled", rtl_enabled);

    const gen_tool = b.addExecutable(.{
        .name = "jaide-futhark-gen",
        .root_source_file = b.path("tools/futhark_gen.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
    });

    const futhark_binary = resolveFutharkBinary(b);

    const kernels_required_entries = [_][]const u8{
        "batch_matmul",     "clip_fisher",      "dot",          "matmul",
        "rank_segments",    "reduce_gradients", "rsf_backward", "rsf_forward",
        "scale_matrix_f16",
    };
    const main_required_entries = [_][]const u8{
        "graph_batch_encode",             "batch_compute_loss",       "batch_compute_loss_masked",
        "batch_forward",                  "batch_gradients_full",     "batch_oftb_backward",
        "batch_oftb_forward",             "batch_rsf_inverse",        "compute_initial_grad_l2",
        "compute_initial_grad_l2_masked", "embedding_backward",       "embedding_backward_padded",
        "embedding_forward",              "embedding_forward_padded", "embedding_spectral_normalize",
        "embedding_update",               "oftb_backward",            "oftb_forward",
        "rsf_backward",                   "rsf_forward",              "scale_matrix_f16",
        "scale_weights_inplace",          "sfd_update_mat",           "training_step",
    };

    const kernels_dir = generateFutharkLibrary(b, gen_tool, futhark_binary, "c", "src/hw/accel/futhark_kernels.fut", "futhark_kernels", &kernels_required_entries, true, null);
    const kernels_run_step = kernels_dir.generated.file.step;
    const kernels_c = kernels_dir.path(b, "futhark_kernels.c");

    const bridge_include = b.path("src/hw/accel");

    const core_relational_mod = b.createModule(.{
        .root_source_file = b.path("src/core_relational/mod.zig"),
        .target = target,
        .optimize = optimize,
    });

    const graph_encode_mod = b.createModule(.{
        .root_source_file = b.path("src/hw/accel/graph_encode.zig"),
        .target = target,
        .optimize = optimize,
    });
    graph_encode_mod.addIncludePath(bridge_include);

    const gpu_coordinator_mod = b.createModule(.{
        .root_source_file = b.path("src/distributed/gpu_coordinator.zig"),
        .target = target,
        .optimize = optimize,
    });

    const inference_server_exe = b.addExecutable(.{
        .name = "jaide-inference-server",
        .root_source_file = b.path("src/inference_server_main.zig"),
        .target = target,
        .optimize = optimize,
    });
    inference_server_exe.linkLibC();
    inference_server_exe.addIncludePath(kernels_dir);
    inference_server_exe.addCSourceFile(.{ .file = kernels_c, .flags = &.{"-O2"} });
    inference_server_exe.root_module.addOptions("build_options", cpu_build_options);
    inference_server_exe.root_module.addImport("core_relational", core_relational_mod);
    b.installArtifact(inference_server_exe);

    const main_cpu_dir = generateFutharkLibrary(b, gen_tool, futhark_binary, "c", "src/hw/accel/main.fut", "main_cpu", &main_required_entries, false, kernels_run_step);
    const main_cpu_c = main_cpu_dir.path(b, "main_cpu.c");
    const bridge_c = b.path("src/hw/accel/graph_bridge.c");

    if (gpu_enabled) {
        const main_gpu_dir = generateFutharkLibrary(b, gen_tool, futhark_binary, "cuda", "src/hw/accel/main.fut", "main_gpu", &main_required_entries, false, kernels_run_step);
        const main_gpu_c = main_gpu_dir.path(b, "main_gpu.c");

        const cuda_include = std.Build.LazyPath{ .cwd_relative = b.fmt("{s}/include", .{cuda_home}) };
        const cuda_lib = std.Build.LazyPath{ .cwd_relative = b.fmt("{s}/lib64", .{cuda_home}) };
        const cuda_lib_stubs = std.Build.LazyPath{ .cwd_relative = b.fmt("{s}/lib64/stubs", .{cuda_home}) };

        const distributed_futhark_exe = b.addExecutable(.{
            .name = "jaide-distributed-futhark",
            .root_source_file = b.path("src/main_distributed_futhark.zig"),
            .target = target,
            .optimize = optimize,
        });
        distributed_futhark_exe.linkLibC();
        // The CUDA-generated library (main_gpu.c, compiled via pinned
        // `futhark cuda --library` from main.fut) already contains every GPU
        // entry point the distributed trainer needs and re-uses the same
        // futhark_context_* and futhark_entry_* symbol names as the CPU
        // library generated from futhark_kernels.fut. Linking both object
        // files into the same binary is therefore a duplicate-symbol linker
        // error, not a missing-symbol one, so only the CUDA library is linked
        // here.
        distributed_futhark_exe.addCSourceFile(.{ .file = main_gpu_c, .flags = &.{"-O2"} });
        distributed_futhark_exe.addCSourceFile(.{ .file = bridge_c, .flags = &.{ "-O2", "-DJAIDE_GRAPH_HEADER_MAIN_GPU" } });
        distributed_futhark_exe.addIncludePath(main_gpu_dir);
        distributed_futhark_exe.addIncludePath(bridge_include);
        distributed_futhark_exe.addIncludePath(cuda_include);
        distributed_futhark_exe.addLibraryPath(cuda_lib);
        distributed_futhark_exe.addLibraryPath(cuda_lib_stubs);
        distributed_futhark_exe.linkSystemLibrary("cuda");
        distributed_futhark_exe.linkSystemLibrary("cudart");
        distributed_futhark_exe.linkSystemLibrary("nvrtc");
        distributed_futhark_exe.linkSystemLibrary("nccl");
        distributed_futhark_exe.linkSystemLibrary("m");
        distributed_futhark_exe.linkSystemLibrary("pthread");
        distributed_futhark_exe.linkSystemLibrary("dl");
        distributed_futhark_exe.root_module.addOptions("build_options", gpu_build_options);
        distributed_futhark_exe.root_module.addImport("core_relational", core_relational_mod);
        b.installArtifact(distributed_futhark_exe);

        const distributed_futhark_install = b.addInstallArtifact(distributed_futhark_exe, .{});
        const distributed_futhark_step = b.step("distributed-futhark", "Build only the Futhark-accelerated distributed trainer");
        distributed_futhark_step.dependOn(&distributed_futhark_install.step);

        const graph_gpu_test_exe = b.addExecutable(.{
            .name = "jaide-graph-gpu-test",
            .root_source_file = b.path("src/tests/graph_gpu_test.zig"),
            .target = target,
            .optimize = optimize,
        });
        graph_gpu_test_exe.linkLibC();
        graph_gpu_test_exe.addCSourceFile(.{ .file = main_gpu_c, .flags = &.{"-O2"} });
        graph_gpu_test_exe.addCSourceFile(.{ .file = bridge_c, .flags = &.{ "-O2", "-DJAIDE_GRAPH_HEADER_MAIN_GPU" } });
        graph_gpu_test_exe.addIncludePath(main_gpu_dir);
        graph_gpu_test_exe.addIncludePath(bridge_include);
        graph_gpu_test_exe.addIncludePath(cuda_include);
        graph_gpu_test_exe.addLibraryPath(cuda_lib);
        graph_gpu_test_exe.addLibraryPath(cuda_lib_stubs);
        graph_gpu_test_exe.linkSystemLibrary("cuda");
        graph_gpu_test_exe.linkSystemLibrary("cudart");
        graph_gpu_test_exe.linkSystemLibrary("nvrtc");
        graph_gpu_test_exe.linkSystemLibrary("nccl");
        graph_gpu_test_exe.linkSystemLibrary("m");
        graph_gpu_test_exe.linkSystemLibrary("pthread");
        graph_gpu_test_exe.linkSystemLibrary("dl");
        graph_gpu_test_exe.root_module.addOptions("build_options", gpu_build_options);
        graph_gpu_test_exe.root_module.addImport("core_relational", core_relational_mod);
        graph_gpu_test_exe.root_module.addImport("graph_encode", graph_encode_mod);
        graph_gpu_test_exe.root_module.addImport("gpu_coordinator", gpu_coordinator_mod);
        b.installArtifact(graph_gpu_test_exe);

        const graph_gpu_run = b.addRunArtifact(graph_gpu_test_exe);
        const graph_gpu_step = b.step("test-graph-gpu", "Run the GPU graph pipeline test binary (requires CUDA GPU)");
        graph_gpu_step.dependOn(&graph_gpu_run.step);
    }

    const graph_interface_test = b.addTest(.{
        .root_source_file = b.path("src/tests/graph_interface_test.zig"),
        .target = target,
        .optimize = optimize,
    });
    graph_interface_test.linkLibC();
    graph_interface_test.addCSourceFile(.{ .file = main_cpu_c, .flags = &.{"-O2"} });
    graph_interface_test.addCSourceFile(.{ .file = bridge_c, .flags = &.{ "-O2", "-DJAIDE_GRAPH_HEADER_MAIN_CPU" } });
    graph_interface_test.addIncludePath(main_cpu_dir);
    graph_interface_test.addIncludePath(bridge_include);
    graph_interface_test.root_module.addImport("core_relational", core_relational_mod);
    graph_interface_test.root_module.addImport("graph_encode", graph_encode_mod);
    const graph_interface_run = b.addRunArtifact(graph_interface_test);
    const graph_interface_step = b.step("test-graph-interface", "Run graph pipeline tests against the generated Futhark C backend");
    graph_interface_step.dependOn(&graph_interface_run.step);

    const TestSpec = struct {
        step: []const u8,
        wrapper: []const u8,
        desc: []const u8,
    };

    const test_specs = [_]TestSpec{
        .{ .step = "test-tensor", .wrapper = "src/test_root_tensor.zig", .desc = "Run tensor tests" },
        .{ .step = "test-memory", .wrapper = "src/test_root_memory.zig", .desc = "Run memory tests" },
        .{ .step = "test-embedding", .wrapper = "src/test_root_embedding.zig", .desc = "Run embedding tests" },
        .{ .step = "test-rsf", .wrapper = "src/test_root_rsf.zig", .desc = "Run RSF tests" },
        .{ .step = "test-oftb", .wrapper = "src/test_root_oftb.zig", .desc = "Run OFTB tests" },
        .{ .step = "test-nsir", .wrapper = "src/test_root_nsir.zig", .desc = "Run NSIR graph tests" },
        .{ .step = "test-reasoning", .wrapper = "src/test_root_reasoning.zig", .desc = "Run reasoning orchestrator tests" },
        .{ .step = "test-crev", .wrapper = "src/test_root_crev.zig", .desc = "Run CREV pipeline tests" },
        .{ .step = "test-surprise", .wrapper = "src/test_root_surprise.zig", .desc = "Run surprise memory tests" },
        .{ .step = "test-temporal", .wrapper = "src/test_root_temporal.zig", .desc = "Run temporal graph tests" },
        .{ .step = "test-vpu", .wrapper = "src/test_root_vpu.zig", .desc = "Run VPU tests" },
        .{ .step = "test-fnds", .wrapper = "src/test_root_fnds.zig", .desc = "Run FNDS tests" },
        .{ .step = "test-formal", .wrapper = "src/test_root_formal.zig", .desc = "Run formal verification tests" },
        .{ .step = "test-security", .wrapper = "src/test_root_security.zig", .desc = "Run security proofs tests" },
        .{ .step = "test-quantum-adapter", .wrapper = "src/test_root_quantum_adapter.zig", .desc = "Run quantum task adapter tests" },
        .{ .step = "test-signal", .wrapper = "src/test_root_signal.zig", .desc = "Run signal propagation tests" },
        .{ .step = "stress-refcount", .wrapper = "src/test_root_stress_refcount.zig", .desc = "Run tensor refcount stress test" },
    };

    const pure_test_specs = [_]TestSpec{
        .{ .step = "test-graph-import", .wrapper = "src/test_root_graph_import.zig", .desc = "Run graph import and contract tests" },
        .{ .step = "test-rgpu", .wrapper = "src/test_root_rgpu.zig", .desc = "Run relational graph distribution tests" },
        .{ .step = "test-coordinator", .wrapper = "src/test_root_coordinator.zig", .desc = "Run GPU coordinator mode tests" },
    };

    const test_all_step = b.step("test-all", "Run all tests");

    inline for (test_specs) |spec| {
        const t = b.addTest(.{
            .root_source_file = b.path(spec.wrapper),
            .target = target,
            .optimize = optimize,
        });
        t.linkLibC();
        t.addCSourceFile(.{ .file = kernels_c, .flags = &.{"-O2"} });
        t.addIncludePath(kernels_dir);
        t.root_module.addOptions("build_options", cpu_build_options);
        const run = b.addRunArtifact(t);
        const step = b.step(spec.step, spec.desc);
        step.dependOn(&run.step);
        test_all_step.dependOn(&run.step);
    }

    inline for (pure_test_specs) |spec| {
        const t = b.addTest(.{
            .root_source_file = b.path(spec.wrapper),
            .target = target,
            .optimize = optimize,
        });
        t.linkLibC();
        t.root_module.addOptions("build_options", cpu_build_options);
        const run = b.addRunArtifact(t);
        const step = b.step(spec.step, spec.desc);
        step.dependOn(&run.step);
        test_all_step.dependOn(&run.step);
    }

    test_all_step.dependOn(&graph_interface_run.step);

    const c_api_test = b.addExecutable(.{
        .name = "jaide-c-api-test",
        .target = target,
        .optimize = optimize,
    });
    c_api_test.addCSourceFile(.{ .file = b.path("src/tests/c_api_test.c"), .flags = &.{"-O2"} });
    c_api_test.addIncludePath(b.path("src/core_relational"));
    c_api_test.linkLibC();
    b.installArtifact(c_api_test);
    const c_api_test_run = b.addRunArtifact(c_api_test);
    const c_api_test_step = b.step("test-c-api", "Run C API test");
    c_api_test_step.dependOn(&c_api_test_run.step);
    test_all_step.dependOn(&c_api_test_run.step);

    if (zk_enabled) {
        const circom_step = b.addSystemCommand(&.{
            "circom",  "src/zk/inference_trace.circom",
            "--r1cs",  "--wasm",
            "--sym",   "-o",
            "src/zk/",
        });
        const snarkjs_setup = b.addSystemCommand(&.{
            "snarkjs",          "groth16",
            "setup",            "src/zk/inference_trace.r1cs",
            "pot12_final.ptau", "src/zk/inference_trace.zkey",
        });
        snarkjs_setup.step.dependOn(&circom_step.step);
        const snarkjs_vkey = b.addSystemCommand(&.{
            "snarkjs",                     "zkey",
            "export",                      "verificationkey",
            "src/zk/inference_trace.zkey", "src/zk/verification_key.json",
        });
        snarkjs_vkey.step.dependOn(&snarkjs_setup.step);
        const zk_step = b.step("zk", "Compile ZK circuits");
        zk_step.dependOn(&snarkjs_vkey.step);
    }

    if (verify_enabled) {
        const lean_step = b.addSystemCommand(&.{ "lake", "build" });
        lean_step.setCwd(b.path("src/verification"));
        const verify_step = b.step("verify", "Run Lean formal verification");
        verify_step.dependOn(&lean_step.step);
        test_all_step.dependOn(&lean_step.step);
    }

    if (rtl_enabled) {
        const ghc_step = b.addSystemCommand(&.{
            "ghc",                         "-O2",                      "-dynamic",                "-shared", "-fPIC",
            "src/hw/rtl/MemoryArbiter.hs", "src/hw/rtl/RankerCore.hs", "src/hw/rtl/SSISearch.hs", "-o",      "src/hw/rtl/librtl_sim.so",
        });
        const rtl_exe = b.addExecutable(.{
            .name = "jaide-rtl-sim",
            .root_source_file = b.path("src/hw/rtl/rtl_sim_main.zig"),
            .target = target,
            .optimize = optimize,
        });
        rtl_exe.linkLibC();
        rtl_exe.step.dependOn(&ghc_step.step);
        b.installArtifact(rtl_exe);
        const rtl_install = b.addInstallArtifact(rtl_exe, .{});
        const rtl_step = b.step("rtl", "Compile Haskell RTL simulation");
        rtl_step.dependOn(&rtl_install.step);
    }

    const bench_deps = b.createModule(.{
        .root_source_file = b.path("src/_bench_deps.zig"),
        .target = target,
        .optimize = optimize,
    });
    bench_deps.addOptions("build_options", cpu_build_options);

    const bench_step = b.step("bench", "Run all benchmarks");

    const bench_sources = [_]struct { name: []const u8, path: []const u8 }{
        .{ .name = "bench-rsf", .path = "src/tests/bench_rsf.zig" },
        .{ .name = "bench-matmul", .path = "src/tests/bench_matmul.zig" },
        .{ .name = "bench-tensor-ops", .path = "src/tests/bench_tensor_ops.zig" },
        .{ .name = "bench-sfd", .path = "src/tests/bench_sfd.zig" },
    };

    inline for (bench_sources) |src| {
        const exe = b.addExecutable(.{
            .name = src.name,
            .root_source_file = b.path(src.path),
            .target = target,
            .optimize = optimize,
        });
        exe.linkLibC();
        exe.addIncludePath(kernels_dir);
        exe.addCSourceFile(.{ .file = kernels_c, .flags = &.{"-O2"} });
        exe.root_module.addOptions("build_options", cpu_build_options);
        exe.root_module.addImport("deps", bench_deps);
        b.installArtifact(exe);
        const run = b.addRunArtifact(exe);
        bench_step.dependOn(&run.step);
    }
}
