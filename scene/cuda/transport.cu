#include <tuple>
#include <vector>

#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define CH 3
#define MAX_STEPS 64

enum Mode { APPLY, RESIDUAL, JACOBI };

struct Cell {
    int i, j, k, c, cell, di;
};

__device__ __forceinline__ Cell unpack(int t, const int* __restrict__ idx, int G) {
    Cell p;
    p.c = t % CH;
    p.cell = idx[t / CH];
    p.di = p.cell * CH + p.c;
    p.k = p.cell % G;
    p.j = (p.cell / G) % G;
    p.i = p.cell / (G * G);
    return p;
}

__device__ __forceinline__ int face0(int i, int j, int k, int G) { return (i * G + j) * G + k; }
__device__ __forceinline__ int face1(int i, int j, int k, int G) { return (i * (G - 1) + j) * G + k; }
__device__ __forceinline__ int face2(int i, int j, int k, int G) { return (i * G + j) * (G - 1) + k; }

static inline int num_blocks(int n, int threads) { return (n + threads - 1) / threads; }

template <Mode MODE>
__global__ void stencil_kernel(
    const float* __restrict__ x, const float* __restrict__ b,
    const float* __restrict__ kf0, const float* __restrict__ kf1, const float* __restrict__ kf2,
    const float* __restrict__ dg, const float* __restrict__ fd,
    const float* __restrict__ mask, const int* __restrict__ idx,
    float* __restrict__ out, int G, float omega, int n)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const Cell p = unpack(t, idx, G);
    const int i = p.i, j = p.j, k = p.k, c = p.c;
    const float xi = x[p.di];
    float acc = 0.f;

#define FLUX(nb, w) acc += (xi - x[(nb) * CH + c] * mask[nb]) * (w)[c]
    if (i > 0)     FLUX(face0(i - 1, j, k, G), kf0 + face0(i - 1, j, k, G) * CH);
    if (i < G - 1) FLUX(face0(i + 1, j, k, G), kf0 + face0(i, j, k, G) * CH);
    if (j > 0)     FLUX(face0(i, j - 1, k, G), kf1 + face1(i, j - 1, k, G) * CH);
    if (j < G - 1) FLUX(face0(i, j + 1, k, G), kf1 + face1(i, j, k, G) * CH);
    if (k > 0)     FLUX(face0(i, j, k - 1, G), kf2 + face2(i, j, k - 1, G) * CH);
    if (k < G - 1) FLUX(face0(i, j, k + 1, G), kf2 + face2(i, j, k, G) * CH);
#undef FLUX

    const float Ax = acc + dg[p.di] * xi;
    if (MODE == APPLY) out[p.di] = Ax;
    if (MODE == RESIDUAL) out[p.di] = b[p.di] - Ax;
    if (MODE == JACOBI) out[p.di] = xi + omega * (b[p.di] - Ax) / fmaxf(fd[p.di] + dg[p.di], 1e-30f);
}

template <Mode MODE>
static void launch_stencil(const torch::Tensor& x, const float* b, const torch::Tensor& kf0,
                           const torch::Tensor& kf1, const torch::Tensor& kf2, const torch::Tensor& dg,
                           const float* fd, const torch::Tensor& mask, const torch::Tensor& idx,
                           torch::Tensor& out, float omega)
{
    const int n = idx.numel() * CH;
    stencil_kernel<MODE><<<num_blocks(n, 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), b, kf0.data_ptr<float>(), kf1.data_ptr<float>(), kf2.data_ptr<float>(),
        dg.data_ptr<float>(), fd, mask.data_ptr<float>(), idx.data_ptr<int>(), out.data_ptr<float>(),
        mask.size(0), omega, n);
}

torch::Tensor apply(torch::Tensor x, torch::Tensor kf0, torch::Tensor kf1, torch::Tensor kf2,
                    torch::Tensor dg, torch::Tensor mask, torch::Tensor idx)
{
    auto out = torch::zeros_like(x);
    launch_stencil<APPLY>(x, nullptr, kf0, kf1, kf2, dg, nullptr, mask, idx, out, 0.f);
    return out;
}

torch::Tensor residual(torch::Tensor x, torch::Tensor b, torch::Tensor kf0, torch::Tensor kf1,
                       torch::Tensor kf2, torch::Tensor dg, torch::Tensor mask, torch::Tensor idx)
{
    auto out = torch::zeros_like(x);
    launch_stencil<RESIDUAL>(x, b.data_ptr<float>(), kf0, kf1, kf2, dg, nullptr, mask, idx, out, 0.f);
    return out;
}

torch::Tensor jacobi(torch::Tensor x, torch::Tensor b, torch::Tensor kf0, torch::Tensor kf1,
                     torch::Tensor kf2, torch::Tensor dg, torch::Tensor fd, torch::Tensor mask,
                     double omega, torch::Tensor idx)
{
    auto out = x.clone();
    launch_stencil<JACOBI>(x, b.data_ptr<float>(), kf0, kf1, kf2, dg, fd.data_ptr<float>(), mask, idx,
                           out, (float)omega);
    return out;
}

__device__ __forceinline__ float conductivity(float ka, float kb, float inv_dx2, float face) {
    ka *= inv_dx2;
    kb *= inv_dx2;
    return 2.0f * ka * kb / fmaxf(ka + kb, 1e-30f) * face;
}

__global__ void assemble_faces_kernel(
    const float* __restrict__ kappa, const float* __restrict__ f0, const float* __restrict__ f1,
    const float* __restrict__ f2, const int* __restrict__ idx, float* __restrict__ kf0,
    float* __restrict__ kf1, float* __restrict__ kf2, float* __restrict__ fd, int G, float inv_dx2, int n)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const Cell p = unpack(t, idx, G);
    const int i = p.i, j = p.j, k = p.k, c = p.c;
    const float ki = kappa[p.di];
    float acc = 0.f;

#define LOWER(nb, f, e) acc += conductivity(ki, kappa[(nb) * CH + c], inv_dx2, f[e])
#define UPPER(nb, f, e, kf)                                                       \
    {                                                                             \
        const float w = conductivity(kappa[(nb) * CH + c], ki, inv_dx2, f[e]);    \
        kf[(e) * CH + c] = w;                                                     \
        acc += w;                                                                 \
    }
    if (i > 0)     LOWER(face0(i - 1, j, k, G), f0, face0(i - 1, j, k, G));
    if (i < G - 1) UPPER(face0(i + 1, j, k, G), f0, face0(i, j, k, G), kf0);
    if (j > 0)     LOWER(face0(i, j - 1, k, G), f1, face1(i, j - 1, k, G));
    if (j < G - 1) UPPER(face0(i, j + 1, k, G), f1, face1(i, j, k, G), kf1);
    if (k > 0)     LOWER(face0(i, j, k - 1, G), f2, face2(i, j, k - 1, G));
    if (k < G - 1) UPPER(face0(i, j, k + 1, G), f2, face2(i, j, k, G), kf2);
#undef LOWER
#undef UPPER
    fd[p.di] = acc;
}

__global__ void assemble_diagonal_kernel(
    const float* __restrict__ sigma_a, const float* __restrict__ occ, const float* __restrict__ area,
    float* __restrict__ dg, float inv_2adx, int n)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const int cell = t / CH;
    dg[t] = fmaxf(sigma_a[t] * occ[cell] + area[cell] * inv_2adx, 1e-20f);
}

std::vector<torch::Tensor> assemble(torch::Tensor kappa, torch::Tensor sigma_a, torch::Tensor occ,
                                    torch::Tensor f0, torch::Tensor f1, torch::Tensor f2,
                                    torch::Tensor area, double inv_dx2, double inv_2adx, torch::Tensor idx)
{
    const int G = occ.size(0);
    auto opt = kappa.options();
    auto kf0 = torch::zeros({G - 1, G, G, CH}, opt);
    auto kf1 = torch::zeros({G, G - 1, G, CH}, opt);
    auto kf2 = torch::zeros({G, G, G - 1, CH}, opt);
    auto fd = torch::zeros({G, G, G, CH}, opt);
    auto dg = torch::empty({G, G, G, CH}, opt);
    auto stream = at::cuda::getCurrentCUDAStream();
    const int n = idx.numel() * CH, nd = G * G * G * CH;
    assemble_faces_kernel<<<num_blocks(n, 256), 256, 0, stream>>>(
        kappa.data_ptr<float>(), f0.data_ptr<float>(), f1.data_ptr<float>(), f2.data_ptr<float>(),
        idx.data_ptr<int>(), kf0.data_ptr<float>(), kf1.data_ptr<float>(), kf2.data_ptr<float>(),
        fd.data_ptr<float>(), G, (float)inv_dx2, n);
    assemble_diagonal_kernel<<<num_blocks(nd, 256), 256, 0, stream>>>(
        sigma_a.data_ptr<float>(), occ.data_ptr<float>(), area.data_ptr<float>(), dg.data_ptr<float>(),
        (float)inv_2adx, nd);
    return {kf0, kf1, kf2, fd, dg};
}

__device__ __forceinline__ float to_voxel(float w, float lo, float extent, int G) {
    const float u = (w - lo) / extent * 2.0f - 1.0f;
    return ((u + 1.0f) * G - 1.0f) / 2.0f;
}

template <int C>
__device__ __forceinline__ void trilinear(const float* __restrict__ grid, int G, float3 v, float* out) {
    const int x0 = (int)floorf(v.x), y0 = (int)floorf(v.y), z0 = (int)floorf(v.z);
    const float wx[2] = {(float)(x0 + 1) - v.x, v.x - (float)x0};
    const float wy[2] = {(float)(y0 + 1) - v.y, v.y - (float)y0};
    const float wz[2] = {(float)(z0 + 1) - v.z, v.z - (float)z0};
    for (int c = 0; c < C; ++c) out[c] = 0.0f;
    for (int n = 0; n < 8; ++n) {
        const int dx = n & 1, dy = (n >> 1) & 1, dz = n >> 2;
        const int x = x0 + dx, y = y0 + dy, z = z0 + dz;
        if (x < 0 || x >= G || y < 0 || y >= G || z < 0 || z >= G) continue;
        const float w = wx[dx] * wy[dy] * wz[dz];
        const int base = ((z * G + y) * G + x) * C;
        for (int c = 0; c < C; ++c) out[c] += grid[base + c] * w;
    }
}

__global__ void single_scatter_kernel(
    const float3* __restrict__ xyz, const float3* __restrict__ wo, const float3* __restrict__ sigma_t,
    const float* __restrict__ occ_grid, const float* __restrict__ src_grid,
    const float* __restrict__ mask_grid, const float* __restrict__ lo, const float* __restrict__ hi,
    int N, int G, int S, int M, float* __restrict__ radiance, float* __restrict__ depth)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float o[3] = {xyz[i].x, xyz[i].y, xyz[i].z};
    const float d[3] = {-wo[i].x, -wo[i].y, -wo[i].z};
    const float st[3] = {sigma_t[i].x, sigma_t[i].y, sigma_t[i].z};
    const float extent[3] = {hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]};

    float t0 = 0.0f, t1 = 1e30f;
    for (int a = 0; a < 3; ++a) {
        const float inv = 1.0f / (fabsf(d[a]) < 1e-9f ? 1e-9f : d[a]);
        const float ta = (lo[a] - o[a]) * inv, tb = (hi[a] - o[a]) * inv;
        t0 = fmaxf(t0, fminf(ta, tb));
        t1 = fminf(t1, fmaxf(ta, tb));
    }
    t1 = fmaxf(t1, 0.0f);
    const float length = fmaxf(t1 - t0, 1e-8f);
    const float ds = length / S;

    auto voxel = [&](float t) {
        return make_float3(to_voxel(o[0] + d[0] * t, lo[0], extent[0], G),
                           to_voxel(o[1] + d[1] * t, lo[1], extent[1], G),
                           to_voxel(o[2] + d[2] * t, lo[2], extent[2], G));
    };

    float occ[MAX_STEPS], cum[MAX_STEPS], acc = 0.0f;
    for (int k = 0; k < S; ++k) {
        trilinear<1>(occ_grid, G, voxel(t0 + (k + 0.5f) / S * length), &occ[k]);
        acc += occ[k] * ds;
        cum[k] = acc;
    }
    const float U = fmaxf(cum[S - 1], 1e-8f);

    float L[3] = {0.0f, 0.0f, 0.0f};
    int k = 0;
    for (int m = 0; m < M; ++m) {
        const float u = (m + 0.5f) / M * U;
        while (k < S - 1 && cum[k] < u) ++k;
        const float start = cum[k] - occ[k] * ds;
        const float t = fminf(fmaxf(t0 + k * ds + (u - start) / fmaxf(occ[k], 1e-4f), 0.0f), t1);
        const float3 v = voxel(t);
        float src[3], coverage;
        trilinear<3>(src_grid, G, v, src);
        trilinear<1>(mask_grid, G, v, &coverage);
        coverage = fmaxf(coverage, 0.25f);
        for (int c = 0; c < 3; ++c) L[c] += src[c] / coverage * expf(-st[c] * u);
    }
    for (int c = 0; c < 3; ++c) radiance[3 * i + c] = L[c] * (U / M) / (4.0f * (float)M_PI);
    depth[i] = U;
}

std::tuple<torch::Tensor, torch::Tensor> single_scatter(
    torch::Tensor xyz, torch::Tensor wo, torch::Tensor sigma_t, torch::Tensor occ, torch::Tensor source,
    torch::Tensor mask, torch::Tensor lo, torch::Tensor hi, int64_t S, int64_t M)
{
    TORCH_CHECK(S > 0 && S <= MAX_STEPS, "number of march steps out of range");
    const int N = xyz.size(0);
    auto radiance = torch::empty({N, 3}, xyz.options());
    auto depth = torch::empty({N}, xyz.options());
    xyz = xyz.contiguous();
    wo = wo.contiguous();
    sigma_t = sigma_t.contiguous();
    single_scatter_kernel<<<num_blocks(N, 128), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const float3*)xyz.data_ptr<float>(), (const float3*)wo.data_ptr<float>(),
        (const float3*)sigma_t.data_ptr<float>(), occ.data_ptr<float>(), source.data_ptr<float>(),
        mask.data_ptr<float>(), lo.data_ptr<float>(), hi.data_ptr<float>(), N, occ.size(0), (int)S, (int)M,
        radiance.data_ptr<float>(), depth.data_ptr<float>());
    return {radiance, depth};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("apply", &apply);
    m.def("residual", &residual);
    m.def("jacobi", &jacobi);
    m.def("assemble", &assemble);
    m.def("single_scatter", &single_scatter);
}
