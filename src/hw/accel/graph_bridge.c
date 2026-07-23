#include "graph_bridge.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(JAIDE_GRAPH_HEADER_MAIN_GPU)
#include "main_gpu.h"
#elif defined(JAIDE_GRAPH_HEADER_MAIN_CPU)
#include "main_cpu.h"
#else
#error "graph_bridge.c requires -DJAIDE_GRAPH_HEADER_MAIN_GPU or -DJAIDE_GRAPH_HEADER_MAIN_CPU"
#endif

static void jaide_capture_futhark_error(struct futhark_context* ctx, struct JaideGraphDiagnostics* diag) {
    if (diag == NULL) {
        return;
    }
    if (ctx == NULL) {
        diag->futhark_error[0] = '\0';
        return;
    }
    char* message = futhark_context_get_error(ctx);
    if (message == NULL) {
        diag->futhark_error[0] = '\0';
        return;
    }
    (void)snprintf(diag->futhark_error, sizeof(diag->futhark_error), "%s", message);
    free(message);
}

static void jaide_diagnostics_begin(struct JaideGraphDiagnostics* diag, uint64_t sample_count, uint64_t edge_slot_count) {
    memset(diag, 0, sizeof(*diag));
    diag->status = JAIDE_GRAPH_OK;
    diag->entry_returncode = -1;
    diag->sync_returncode = -1;
    diag->sample_count = sample_count;
    int64_t node_rows = (sample_count > (uint64_t)INT64_MAX) ? INT64_MAX : (int64_t)sample_count;
    int64_t edge_rows = (edge_slot_count > (uint64_t)INT64_MAX) ? INT64_MAX : (int64_t)edge_slot_count;
    diag->expected_shape[JAIDE_GRAPH_OUTPUT_HASHES_INDEX] = node_rows;
    diag->expected_shape[JAIDE_GRAPH_OUTPUT_RE_A_INDEX] = node_rows;
    diag->expected_shape[JAIDE_GRAPH_OUTPUT_IM_A_INDEX] = node_rows;
    diag->expected_shape[JAIDE_GRAPH_OUTPUT_RE_B_INDEX] = node_rows;
    diag->expected_shape[JAIDE_GRAPH_OUTPUT_IM_B_INDEX] = node_rows;
    diag->expected_shape[JAIDE_GRAPH_OUTPUT_EDGE_SRCS_INDEX] = edge_rows;
    diag->expected_shape[JAIDE_GRAPH_OUTPUT_EDGE_TGTS_INDEX] = edge_rows;
    for (int i = 0; i < JAIDE_GRAPH_OUTPUT_COUNT; ++i) {
        diag->actual_shape[i] = -1;
    }
}

static void jaide_zero_output(struct JaideGraphOutput* out) {
    memset(out, 0, sizeof(*out));
}

void jaide_graph_output_release(struct JaideGraphOutput* out) {
    if (out == NULL) {
        return;
    }
    free(out->hashes);
    free(out->re_a);
    free(out->im_a);
    free(out->re_b);
    free(out->im_b);
    free(out->edge_srcs);
    free(out->edge_tgts);
    jaide_zero_output(out);
}

static void jaide_free_device_outputs(
    struct futhark_context* ctx,
    struct futhark_u64_1d* out_hashes,
    struct futhark_f32_1d* out_re_a,
    struct futhark_f32_1d* out_im_a,
    struct futhark_f32_1d* out_re_b,
    struct futhark_f32_1d* out_im_b,
    struct futhark_i64_1d* out_edge_srcs,
    struct futhark_i64_1d* out_edge_tgts
) {
    if (out_hashes != NULL) {
        (void)futhark_free_u64_1d(ctx, out_hashes);
    }
    if (out_re_a != NULL) {
        (void)futhark_free_f32_1d(ctx, out_re_a);
    }
    if (out_im_a != NULL) {
        (void)futhark_free_f32_1d(ctx, out_im_a);
    }
    if (out_re_b != NULL) {
        (void)futhark_free_f32_1d(ctx, out_re_b);
    }
    if (out_im_b != NULL) {
        (void)futhark_free_f32_1d(ctx, out_im_b);
    }
    if (out_edge_srcs != NULL) {
        (void)futhark_free_i64_1d(ctx, out_edge_srcs);
    }
    if (out_edge_tgts != NULL) {
        (void)futhark_free_i64_1d(ctx, out_edge_tgts);
    }
}

static uint32_t jaide_output_mask(
    struct futhark_u64_1d* out_hashes,
    struct futhark_f32_1d* out_re_a,
    struct futhark_f32_1d* out_im_a,
    struct futhark_f32_1d* out_re_b,
    struct futhark_f32_1d* out_im_b,
    struct futhark_i64_1d* out_edge_srcs,
    struct futhark_i64_1d* out_edge_tgts
) {
    uint32_t mask = 0;
    if (out_hashes != NULL) mask |= (1u << JAIDE_GRAPH_OUTPUT_HASHES_INDEX);
    if (out_re_a != NULL) mask |= (1u << JAIDE_GRAPH_OUTPUT_RE_A_INDEX);
    if (out_im_a != NULL) mask |= (1u << JAIDE_GRAPH_OUTPUT_IM_A_INDEX);
    if (out_re_b != NULL) mask |= (1u << JAIDE_GRAPH_OUTPUT_RE_B_INDEX);
    if (out_im_b != NULL) mask |= (1u << JAIDE_GRAPH_OUTPUT_IM_B_INDEX);
    if (out_edge_srcs != NULL) mask |= (1u << JAIDE_GRAPH_OUTPUT_EDGE_SRCS_INDEX);
    if (out_edge_tgts != NULL) mask |= (1u << JAIDE_GRAPH_OUTPUT_EDGE_TGTS_INDEX);
    return mask;
}

int32_t jaide_graph_batch_encode(
    struct futhark_context* ctx,
    const uint64_t* hashes,
    uint64_t hash_count,
    uint64_t seed,
    struct JaideGraphOutput* out,
    struct JaideGraphDiagnostics* diag
) {
    if (out == NULL || diag == NULL) {
        return JAIDE_GRAPH_INVALID_ARGUMENT;
    }

    jaide_zero_output(out);

    uint64_t edge_slot_count = 0;
    if (hash_count > UINT64_MAX / (uint64_t)JAIDE_GRAPH_EDGE_SLOTS_PER_NODE) {
        jaide_diagnostics_begin(diag, hash_count, 0);
        diag->status = JAIDE_GRAPH_LENGTH_OVERFLOW;
        return diag->status;
    }
    edge_slot_count = hash_count * (uint64_t)JAIDE_GRAPH_EDGE_SLOTS_PER_NODE;

    jaide_diagnostics_begin(diag, hash_count, edge_slot_count);

    if (ctx == NULL || hashes == NULL || hash_count == 0) {
        diag->context_valid = (ctx != NULL) ? 1 : 0;
        diag->status = JAIDE_GRAPH_INVALID_ARGUMENT;
        return diag->status;
    }
    diag->context_valid = 1;

    if (hash_count > (uint64_t)INT64_MAX) {
        diag->status = JAIDE_GRAPH_LENGTH_OVERFLOW;
        return diag->status;
    }

    if (hash_count > (uint64_t)(SIZE_MAX / sizeof(uint64_t)) ||
        hash_count > (uint64_t)(SIZE_MAX / sizeof(float)) ||
        edge_slot_count > (uint64_t)(SIZE_MAX / sizeof(int64_t))) {
        diag->status = JAIDE_GRAPH_BYTE_COUNT_OVERFLOW;
        return diag->status;
    }

    struct futhark_u64_1d* input = futhark_new_u64_1d(ctx, hashes, (int64_t)hash_count);
    if (input == NULL) {
        diag->status = JAIDE_GRAPH_INPUT_ARRAY_CREATION_FAILED;
        jaide_capture_futhark_error(ctx, diag);
        return diag->status;
    }
    diag->input_valid = 1;

    struct futhark_u64_1d* out_hashes = NULL;
    struct futhark_f32_1d* out_re_a = NULL;
    struct futhark_f32_1d* out_im_a = NULL;
    struct futhark_f32_1d* out_re_b = NULL;
    struct futhark_f32_1d* out_im_b = NULL;
    struct futhark_i64_1d* out_edge_srcs = NULL;
    struct futhark_i64_1d* out_edge_tgts = NULL;

    int32_t finish_status = JAIDE_GRAPH_RUNTIME_ERROR;

    const int entry_rc = futhark_entry_graph_batch_encode(
        ctx,
        &out_hashes,
        &out_re_a,
        &out_im_a,
        &out_re_b,
        &out_im_b,
        &out_edge_srcs,
        &out_edge_tgts,
        input,
        seed
    );
    diag->entry_returncode = entry_rc;

    diag->output_valid_mask = jaide_output_mask(
        out_hashes, out_re_a, out_im_a, out_re_b, out_im_b, out_edge_srcs, out_edge_tgts
    );

    const int sync_rc = futhark_context_sync(ctx);
    diag->sync_returncode = sync_rc;

    if (entry_rc != 0 || sync_rc != 0) {
        finish_status = (entry_rc != 0) ? JAIDE_GRAPH_ENTRY_INVOCATION_FAILED : JAIDE_GRAPH_CONTEXT_SYNC_FAILED;
        jaide_capture_futhark_error(ctx, diag);
        goto device_cleanup;
    }

    if (out_hashes == NULL) { finish_status = JAIDE_GRAPH_NULL_HASHES_OUTPUT; goto device_cleanup; }
    if (out_re_a == NULL) { finish_status = JAIDE_GRAPH_NULL_RE_A_OUTPUT; goto device_cleanup; }
    if (out_im_a == NULL) { finish_status = JAIDE_GRAPH_NULL_IM_A_OUTPUT; goto device_cleanup; }
    if (out_re_b == NULL) { finish_status = JAIDE_GRAPH_NULL_RE_B_OUTPUT; goto device_cleanup; }
    if (out_im_b == NULL) { finish_status = JAIDE_GRAPH_NULL_IM_B_OUTPUT; goto device_cleanup; }
    if (out_edge_srcs == NULL) { finish_status = JAIDE_GRAPH_NULL_EDGE_SRCS_OUTPUT; goto device_cleanup; }
    if (out_edge_tgts == NULL) { finish_status = JAIDE_GRAPH_NULL_EDGE_TGTS_OUTPUT; goto device_cleanup; }

    const int64_t rows_n = (int64_t)hash_count;
    const int64_t rows_ne = (int64_t)edge_slot_count;

    diag->actual_shape[JAIDE_GRAPH_OUTPUT_HASHES_INDEX] = futhark_shape_u64_1d(ctx, out_hashes)[0];
    diag->actual_shape[JAIDE_GRAPH_OUTPUT_RE_A_INDEX] = futhark_shape_f32_1d(ctx, out_re_a)[0];
    diag->actual_shape[JAIDE_GRAPH_OUTPUT_IM_A_INDEX] = futhark_shape_f32_1d(ctx, out_im_a)[0];
    diag->actual_shape[JAIDE_GRAPH_OUTPUT_RE_B_INDEX] = futhark_shape_f32_1d(ctx, out_re_b)[0];
    diag->actual_shape[JAIDE_GRAPH_OUTPUT_IM_B_INDEX] = futhark_shape_f32_1d(ctx, out_im_b)[0];
    diag->actual_shape[JAIDE_GRAPH_OUTPUT_EDGE_SRCS_INDEX] = futhark_shape_i64_1d(ctx, out_edge_srcs)[0];
    diag->actual_shape[JAIDE_GRAPH_OUTPUT_EDGE_TGTS_INDEX] = futhark_shape_i64_1d(ctx, out_edge_tgts)[0];

    if (diag->actual_shape[JAIDE_GRAPH_OUTPUT_HASHES_INDEX] != rows_n) { finish_status = JAIDE_GRAPH_HASHES_SHAPE_MISMATCH; goto device_cleanup; }
    if (diag->actual_shape[JAIDE_GRAPH_OUTPUT_RE_A_INDEX] != rows_n) { finish_status = JAIDE_GRAPH_RE_A_SHAPE_MISMATCH; goto device_cleanup; }
    if (diag->actual_shape[JAIDE_GRAPH_OUTPUT_IM_A_INDEX] != rows_n) { finish_status = JAIDE_GRAPH_IM_A_SHAPE_MISMATCH; goto device_cleanup; }
    if (diag->actual_shape[JAIDE_GRAPH_OUTPUT_RE_B_INDEX] != rows_n) { finish_status = JAIDE_GRAPH_RE_B_SHAPE_MISMATCH; goto device_cleanup; }
    if (diag->actual_shape[JAIDE_GRAPH_OUTPUT_IM_B_INDEX] != rows_n) { finish_status = JAIDE_GRAPH_IM_B_SHAPE_MISMATCH; goto device_cleanup; }
    if (diag->actual_shape[JAIDE_GRAPH_OUTPUT_EDGE_SRCS_INDEX] != rows_ne) { finish_status = JAIDE_GRAPH_EDGE_SRCS_SHAPE_MISMATCH; goto device_cleanup; }
    if (diag->actual_shape[JAIDE_GRAPH_OUTPUT_EDGE_TGTS_INDEX] != rows_ne) { finish_status = JAIDE_GRAPH_EDGE_TGTS_SHAPE_MISMATCH; goto device_cleanup; }

    uint64_t* host_hashes = (uint64_t*)malloc((size_t)hash_count * sizeof(uint64_t));
    float* host_re_a = (float*)malloc((size_t)hash_count * sizeof(float));
    float* host_im_a = (float*)malloc((size_t)hash_count * sizeof(float));
    float* host_re_b = (float*)malloc((size_t)hash_count * sizeof(float));
    float* host_im_b = (float*)malloc((size_t)hash_count * sizeof(float));
    int64_t* host_edge_srcs = (int64_t*)malloc((size_t)edge_slot_count * sizeof(int64_t));
    int64_t* host_edge_tgts = (int64_t*)malloc((size_t)edge_slot_count * sizeof(int64_t));

    if (host_hashes == NULL || host_re_a == NULL || host_im_a == NULL ||
        host_re_b == NULL || host_im_b == NULL || host_edge_srcs == NULL || host_edge_tgts == NULL) {
        free(host_hashes);
        free(host_re_a);
        free(host_im_a);
        free(host_re_b);
        free(host_im_b);
        free(host_edge_srcs);
        free(host_edge_tgts);
        finish_status = JAIDE_GRAPH_HOST_ALLOCATION_FAILED;
        goto device_cleanup;
    }

    if (futhark_values_u64_1d(ctx, out_hashes, host_hashes) != 0) {
        finish_status = JAIDE_GRAPH_HASHES_TRANSFER_FAILED;
        jaide_capture_futhark_error(ctx, diag);
        goto host_cleanup;
    }
    if (futhark_values_f32_1d(ctx, out_re_a, host_re_a) != 0) {
        finish_status = JAIDE_GRAPH_RE_A_TRANSFER_FAILED;
        jaide_capture_futhark_error(ctx, diag);
        goto host_cleanup;
    }
    if (futhark_values_f32_1d(ctx, out_im_a, host_im_a) != 0) {
        finish_status = JAIDE_GRAPH_IM_A_TRANSFER_FAILED;
        jaide_capture_futhark_error(ctx, diag);
        goto host_cleanup;
    }
    if (futhark_values_f32_1d(ctx, out_re_b, host_re_b) != 0) {
        finish_status = JAIDE_GRAPH_RE_B_TRANSFER_FAILED;
        jaide_capture_futhark_error(ctx, diag);
        goto host_cleanup;
    }
    if (futhark_values_f32_1d(ctx, out_im_b, host_im_b) != 0) {
        finish_status = JAIDE_GRAPH_IM_B_TRANSFER_FAILED;
        jaide_capture_futhark_error(ctx, diag);
        goto host_cleanup;
    }
    if (futhark_values_i64_1d(ctx, out_edge_srcs, host_edge_srcs) != 0) {
        finish_status = JAIDE_GRAPH_EDGE_SRCS_TRANSFER_FAILED;
        jaide_capture_futhark_error(ctx, diag);
        goto host_cleanup;
    }
    if (futhark_values_i64_1d(ctx, out_edge_tgts, host_edge_tgts) != 0) {
        finish_status = JAIDE_GRAPH_EDGE_TGTS_TRANSFER_FAILED;
        jaide_capture_futhark_error(ctx, diag);
        goto host_cleanup;
    }

    out->hashes = host_hashes;
    out->re_a = host_re_a;
    out->im_a = host_im_a;
    out->re_b = host_re_b;
    out->im_b = host_im_b;
    out->edge_srcs = host_edge_srcs;
    out->edge_tgts = host_edge_tgts;
    out->node_count = hash_count;
    out->edge_slot_count = edge_slot_count;

    host_hashes = NULL;
    host_re_a = NULL;
    host_im_a = NULL;
    host_re_b = NULL;
    host_im_b = NULL;
    host_edge_srcs = NULL;
    host_edge_tgts = NULL;

    finish_status = JAIDE_GRAPH_OK;

host_cleanup:
    free(host_hashes);
    free(host_re_a);
    free(host_im_a);
    free(host_re_b);
    free(host_im_b);
    free(host_edge_srcs);
    free(host_edge_tgts);

device_cleanup:
    jaide_free_device_outputs(ctx, out_hashes, out_re_a, out_im_a, out_re_b, out_im_b, out_edge_srcs, out_edge_tgts);
    (void)futhark_free_u64_1d(ctx, input);

    diag->status = finish_status;
    return diag->status;
}

const char* jaide_graph_status_name(int32_t status) {
    switch (status) {
        case JAIDE_GRAPH_OK: return "JAIDE_GRAPH_OK";
        case JAIDE_GRAPH_INVALID_ARGUMENT: return "JAIDE_GRAPH_INVALID_ARGUMENT";
        case JAIDE_GRAPH_LENGTH_OVERFLOW: return "JAIDE_GRAPH_LENGTH_OVERFLOW";
        case JAIDE_GRAPH_BYTE_COUNT_OVERFLOW: return "JAIDE_GRAPH_BYTE_COUNT_OVERFLOW";
        case JAIDE_GRAPH_HOST_ALLOCATION_FAILED: return "JAIDE_GRAPH_HOST_ALLOCATION_FAILED";
        case JAIDE_GRAPH_INPUT_ARRAY_CREATION_FAILED: return "JAIDE_GRAPH_INPUT_ARRAY_CREATION_FAILED";
        case JAIDE_GRAPH_ENTRY_INVOCATION_FAILED: return "JAIDE_GRAPH_ENTRY_INVOCATION_FAILED";
        case JAIDE_GRAPH_CONTEXT_SYNC_FAILED: return "JAIDE_GRAPH_CONTEXT_SYNC_FAILED";
        case JAIDE_GRAPH_NULL_HASHES_OUTPUT: return "JAIDE_GRAPH_NULL_HASHES_OUTPUT";
        case JAIDE_GRAPH_NULL_RE_A_OUTPUT: return "JAIDE_GRAPH_NULL_RE_A_OUTPUT";
        case JAIDE_GRAPH_NULL_IM_A_OUTPUT: return "JAIDE_GRAPH_NULL_IM_A_OUTPUT";
        case JAIDE_GRAPH_NULL_RE_B_OUTPUT: return "JAIDE_GRAPH_NULL_RE_B_OUTPUT";
        case JAIDE_GRAPH_NULL_IM_B_OUTPUT: return "JAIDE_GRAPH_NULL_IM_B_OUTPUT";
        case JAIDE_GRAPH_NULL_EDGE_SRCS_OUTPUT: return "JAIDE_GRAPH_NULL_EDGE_SRCS_OUTPUT";
        case JAIDE_GRAPH_NULL_EDGE_TGTS_OUTPUT: return "JAIDE_GRAPH_NULL_EDGE_TGTS_OUTPUT";
        case JAIDE_GRAPH_HASHES_SHAPE_MISMATCH: return "JAIDE_GRAPH_HASHES_SHAPE_MISMATCH";
        case JAIDE_GRAPH_RE_A_SHAPE_MISMATCH: return "JAIDE_GRAPH_RE_A_SHAPE_MISMATCH";
        case JAIDE_GRAPH_IM_A_SHAPE_MISMATCH: return "JAIDE_GRAPH_IM_A_SHAPE_MISMATCH";
        case JAIDE_GRAPH_RE_B_SHAPE_MISMATCH: return "JAIDE_GRAPH_RE_B_SHAPE_MISMATCH";
        case JAIDE_GRAPH_IM_B_SHAPE_MISMATCH: return "JAIDE_GRAPH_IM_B_SHAPE_MISMATCH";
        case JAIDE_GRAPH_EDGE_SRCS_SHAPE_MISMATCH: return "JAIDE_GRAPH_EDGE_SRCS_SHAPE_MISMATCH";
        case JAIDE_GRAPH_EDGE_TGTS_SHAPE_MISMATCH: return "JAIDE_GRAPH_EDGE_TGTS_SHAPE_MISMATCH";
        case JAIDE_GRAPH_HASHES_TRANSFER_FAILED: return "JAIDE_GRAPH_HASHES_TRANSFER_FAILED";
        case JAIDE_GRAPH_RE_A_TRANSFER_FAILED: return "JAIDE_GRAPH_RE_A_TRANSFER_FAILED";
        case JAIDE_GRAPH_IM_A_TRANSFER_FAILED: return "JAIDE_GRAPH_IM_A_TRANSFER_FAILED";
        case JAIDE_GRAPH_RE_B_TRANSFER_FAILED: return "JAIDE_GRAPH_RE_B_TRANSFER_FAILED";
        case JAIDE_GRAPH_IM_B_TRANSFER_FAILED: return "JAIDE_GRAPH_IM_B_TRANSFER_FAILED";
        case JAIDE_GRAPH_EDGE_SRCS_TRANSFER_FAILED: return "JAIDE_GRAPH_EDGE_SRCS_TRANSFER_FAILED";
        case JAIDE_GRAPH_EDGE_TGTS_TRANSFER_FAILED: return "JAIDE_GRAPH_EDGE_TGTS_TRANSFER_FAILED";
        case JAIDE_GRAPH_RUNTIME_ERROR: return "JAIDE_GRAPH_RUNTIME_ERROR";
        default: return "JAIDE_GRAPH_UNKNOWN_STATUS";
    }
}
