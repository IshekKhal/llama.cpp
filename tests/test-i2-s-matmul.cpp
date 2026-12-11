// Test valid BitRun I2_S tensors, not the approximation error of ternary quantization.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {
struct shape {
    int  m, n, k, threads;
    int  slices  = 1;
    bool strided = false;
};

void require(bool ok, const char * message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

// I2_S packs 128 ternary weights as 32 bytes, with four 32-element planes.
// Keep original integers for the independent scalar arithmetic oracle.
struct fixture {
    std::vector<int8_t>  weights;
    std::vector<uint8_t> packed, q8;
    std::vector<float>   activations, dequant;
    float                scale;
    size_t               q8_stride;

    fixture(const shape & s, uint32_t seed) :
        weights(size_t(s.m) * s.k),
        packed(size_t(s.m) * s.k / 4 + 32, 0),
        activations(size_t(s.n) * s.slices * s.k),
        q8_stride(ggml_row_size(GGML_TYPE_Q8_0, s.k)) {
        std::mt19937 rng(seed);
        const float  scales[] = { 0.125f, 0.75f, 1.0f, 2.5f };
        scale                 = scales[seed % 4];
        for (int w = 0; w < s.m; ++w) {
            for (int k = 0; k < s.k; ++k) {
                int value = int(rng() % 3) - 1;
                switch ((w + seed) % 7) {
                    case 0:
                        value = 0;
                        break;
                    case 1:
                        value = -1;
                        break;
                    case 2:
                        value = 1;
                        break;
                    default:
                        break;
                }
                weights[size_t(w) * s.k + k] = int8_t(value);
                const size_t byte            = size_t(w) * (s.k / 4) + (k / 128) * 32 + k % 32;
                const int    shift           = 6 - 2 * ((k % 128) / 32);
                packed[byte] |= uint8_t((value + 1) << shift);
            }
        }
        std::memcpy(packed.data() + size_t(s.m) * s.k / 4, &scale, sizeof(scale));
        for (int a = 0; a < s.n * s.slices; ++a) {
            for (int k = 0; k < s.k; ++k) {
                const float v                    = float(int(rng() % 255) - 127) / 64.0f;
                activations[size_t(a) * s.k + k] = (a + seed) % 11 == 0 ? 0.0f : std::ldexp(v, (a + k / 32) % 7 - 3);
            }
        }
        q8.resize(size_t(s.n) * s.slices * q8_stride);
        dequant.resize(activations.size());
        const auto * quant = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
        const auto * deq   = ggml_get_type_traits(GGML_TYPE_Q8_0);
        for (int a = 0; a < s.n * s.slices; ++a) {
            quant->from_float(activations.data() + size_t(a) * s.k, q8.data() + size_t(a) * q8_stride, s.k);
            deq->to_float(q8.data() + size_t(a) * q8_stride, dequant.data() + size_t(a) * s.k, s.k);
        }
    }
};

// Same Q8_0 quantization as CPU, independent scalar dot-product in double.
// This intentionally excludes the approximation error of F32 -> Q8_0.
void compare(float           got,
             const shape &   s,
             const fixture & f,
             int             w,
             int             a,
             float           scale,
             const char *    path,
             double &        max_error) {
    double expected = 0.0, l1 = 0.0;
    for (int k = 0; k < s.k; ++k) {
        const double term = double(f.weights[size_t(w) * s.k + k]) * f.dequant[size_t(a) * s.k + k];
        expected += term;
        l1 += std::abs(term);
    }
    expected *= scale;
    const double tolerance = 1e-4 + 2e-6 * l1 * std::abs(scale);
    const double error     = std::abs(double(got) - expected);
    if (!std::isfinite(got) || error > tolerance) {
        std::fprintf(
            stderr,
            "FAIL %s M=%d N=%d K=%d threads=%d slices=%d strided=%d w=%d a=%d got=%.9g expected=%.9g error=%.9g tol=%.9g\n",
            path, s.m, s.n, s.k, s.threads, s.slices, int(s.strided), w, a, double(got), expected, error, tolerance);
        std::exit(1);
    }
    max_error = std::max(max_error, error);
}

void test_vec_dot() {
    const auto * traits = ggml_get_type_traits_cpu(GGML_TYPE_I2_S);
    std::printf("I2_S registered nrows=%lld\n", (long long) traits->nrows);
    for (int nrc : { 1, 2, 4 }) {
        if (nrc > traits->nrows)
            continue;
        double max_error = 0.0;
        for (int k : { 128, 256, 384, 1024, 3072, 4096 }) {
            const shape s{ nrc, nrc, k, 1 };
            for (uint32_t seed = 11; seed < 19; ++seed) {
                const fixture        f(s, seed);
                const size_t         bx = size_t(k / 4) + 32;
                const size_t         by = f.q8_stride + 32;
                std::vector<uint8_t> x(bx * nrc, 0), y(by * nrc, 0);
                for (int r = 0; r < nrc; ++r) {
                    std::memcpy(x.data() + r * bx, f.packed.data() + r * (k / 4), k / 4);
                    std::memcpy(y.data() + r * by, f.q8.data() + r * f.q8_stride, f.q8_stride);
                }
                constexpr size_t   bs = 16;  // output stride in float elements
                std::vector<float> out(bs * nrc, std::numeric_limits<float>::quiet_NaN());
                traits->vec_dot(k, out.data(), nrc == 1 ? 0 : bs, x.data(), nrc == 1 ? 0 : bx, y.data(),
                                nrc == 1 ? 0 : by, nrc);
                for (int a = 0; a < nrc; ++a) {
                    for (int w = 0; w < nrc; ++w) {
                        compare(out[a * bs + w], s, f, w, a, 1.0f, "vec_dot", max_error);
                    }
                    for (size_t w = nrc; w < bs; ++w) {
                        require(std::isnan(out[a * bs + w]), "vec_dot overwrote padding");
                    }
                }
            }
        }
        std::printf("PASS vec_dot nrc=%d max_error=%.9g\n", nrc, max_error);
    }
}

void test_matmul(ggml_backend_t cpu, const shape & s, uint32_t seed) {
    const fixture  f(s, seed);
    // Backend allocator reserves the tensor-wide scale trailer included in ggml_nbytes.
    ggml_context * ctx = ggml_init({ ggml_graph_overhead() + 8 * ggml_tensor_overhead() + 4096, nullptr, true });
    require(ctx != nullptr, "ggml_init failed");
    auto * a       = ggml_new_tensor_2d(ctx, GGML_TYPE_I2_S, s.k, s.m);
    auto * storage = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, s.k + (s.strided ? 16 : 0), s.n, s.slices);
    auto * b       = s.strided ? ggml_view_2d(ctx, storage, s.k, s.n, storage->nb[1], 0) : storage;
    auto * out     = ggml_mul_mat(ctx, a, b);
    auto * graph   = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    require(ggml_nbytes(a) == f.packed.size(), "unexpected I2_S tensor size");
    require(ggml_backend_buft_get_alloc_size(ggml_backend_get_default_buffer_type(cpu), a) >= f.packed.size(),
            "backend I2_S allocation too small");
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    require(buffer != nullptr, "backend allocation failed");
    ggml_backend_tensor_set(a, f.packed.data(), 0, f.packed.size());
    if (s.strided) {
        require(s.slices == 1, "strided test only supports one slice");
        std::vector<float> padded(size_t(s.n) * (s.k + 16), 999.0f);
        for (int i = 0; i < s.n; ++i) {
            std::copy_n(f.activations.data() + size_t(i) * s.k, s.k, padded.data() + size_t(i) * (s.k + 16));
        }
        ggml_backend_tensor_set(storage, padded.data(), 0, padded.size() * sizeof(float));
    } else {
        ggml_backend_tensor_set(b, f.activations.data(), 0, f.activations.size() * sizeof(float));
    }
    const size_t             count = size_t(s.m) * s.n * s.slices;
    std::vector<float>       got(count), reference(count);
    const std::vector<float> poison(count, std::numeric_limits<float>::quiet_NaN());
    ggml_backend_cpu_set_n_threads(cpu, s.threads);
    double max_error = 0.0, max_delta = 0.0;
    for (bool ref : { true, false }) {
        ggml_backend_cpu_set_use_ref(cpu, ref);
        ggml_backend_tensor_set(out, poison.data(), 0, count * sizeof(float));
        require(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS, "CPU graph compute failed");
        ggml_backend_tensor_get(out, got.data(), 0, count * sizeof(float));
        for (int i = 0; i < s.n * s.slices; ++i) {
            for (int w = 0; w < s.m; ++w) {
                const size_t pos = size_t(i) * s.m + w;
                compare(got[pos], s, f, w, i, f.scale, ref ? "reference" : "optimized", max_error);
                if (!ref)
                    max_delta = std::max(max_delta, std::abs(double(got[pos]) - reference[pos]));
            }
        }
        if (ref)
            reference = got;
    }
    std::printf(
        "PASS matmul M=%d N=%d K=%d threads=%d slices=%d strided=%d scale=%.3g max_error=%.9g max_ref_delta=%.9g\n",
        s.m, s.n, s.k, s.threads, s.slices, int(s.strided), double(f.scale), max_error, max_delta);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}
}  // namespace

int main() {
    auto * cpu = ggml_backend_cpu_init();
    require(cpu != nullptr, "CPU backend init failed");
    test_vec_dot();
    const shape cases[] = {
        { 1, 1, 128, 1 },
        { 2, 2, 128, 1 },
        { 3, 3, 128, 1 },
        { 4, 4, 128, 1 },
        { 4, 8, 128, 1 },
        { 4, 9, 256, 1 },
        { 5, 7, 384, 1 },
        { 7, 8, 256, 2 },
        { 8, 4, 128, 1 },
        { 8, 8, 256, 1 },
        { 8, 16, 384, 1 },
        { 15, 17, 256, 3 },
        { 16, 16, 1024, 1 },
        { 16, 17, 384, 4 },
        { 17, 15, 384, 6 },
        { 17, 33, 1024, 10 },
        { 31, 32, 256, 3 },
        { 32, 31, 384, 8 },
        { 33, 33, 1024, 10 },
        { 257, 1, 3072, 10 },
        { 257, 33, 1024, 10 },
        { 33, 926, 1024, 10 },
        { 16, 1024, 3072, 10 },
        { 8, 8, 256, 1, 1, true },
        { 17, 19, 384, 3, 1, true },
        { 8, 9, 256, 3, 2 },
        { 17, 5, 384, 4, 3 },
    };
    uint32_t seed  = 10;
    size_t   count = 0;
    for (const shape & s : cases) {
        test_matmul(cpu, s, seed++);
        ++count;
    }
    std::mt19937 rng(0x1234abcd);
    for (int i = 0; i < 32; ++i) {
        const shape s{ 1 + int(rng() % 70), 1 + int(rng() % 70), 128 * (1 + int(rng() % 8)), 1 + int(rng() % 10) };
        test_matmul(cpu, s, seed++);
        ++count;
    }
    ggml_backend_free(cpu);
    std::printf("PASS all %zu matmul cases (reference and optimized)\n", count);
    return 0;
}
