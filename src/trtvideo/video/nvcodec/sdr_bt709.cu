// Match the CV-CUDA U8 stage boundaries, including round-to-nearest-even.
// Each thread owns one chroma sample and the corresponding 2x2 luma block.
__device__ int clip8(int x) { return max(0, min(x, 255)); }
__device__ int quantize(float x) { return clip8(__float2int_rn(x)); }
__device__ int from_q14(int x) { return (x + 8192) >> 14; }
__device__ int expand_uv(int v) {
    return quantize(fmaf(v, 255.f / 224, 128.f * (1.0 - 255.0 / 224))) - 128;
}
__device__ int compress_uv(int sum) {
    return quantize(fmaf(clip8(128 + sum / 4), 224.f / 255, 128.f * (1.0 - 224.0 / 255)));
}

extern "C" __global__ void sdr_input(const unsigned char *src, float *rgb, int pitch, int w, int h) {
    const int x = 2 * (blockIdx.x * blockDim.x + threadIdx.x);
    const int y = 2 * (blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) return;
    const unsigned char *uv = src + (size_t(h) + y / 2) * pitch + x;
    const int u = expand_uv(uv[0]), v = expand_uv(uv[1]);
    const int dr = from_q14(25802 * v), dg = from_q14(-3069 * u - 7670 * v);
    const int db = from_q14(30402 * u);
    const size_t plane = size_t(w) * h;
    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 2; ++i) {
            const size_t k = size_t(y + j) * w + x + i;
            const int luma = quantize(fmaf(src[size_t(y + j) * pitch + x + i],
                                           255.f / 219, -16. * 255 / 219));
            rgb[k] = clip8(luma + dr) * (1.f / 255);
            rgb[plane + k] = clip8(luma + dg) * (1.f / 255);
            rgb[2 * plane + k] = clip8(luma + db) * (1.f / 255);
        }
    }
}

extern "C" __global__ void sdr_output(const float *rgb, unsigned char *dst, int pitch, int w, int h) {
    const int x = 2 * (blockIdx.x * blockDim.x + threadIdx.x);
    const int y = 2 * (blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) return;
    const size_t plane = size_t(w) * h;
    int su = 0, sv = 0;
    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 2; ++i) {
            const size_t k = size_t(y + j) * w + x + i;
            const int r = quantize(rgb[k] * 255), g = quantize(rgb[plane + k] * 255);
            const int b = quantize(rgb[2 * plane + k] * 255);
            const int luma = from_q14(3483 * r + 11718 * g + 1183 * b);
            dst[size_t(y + j) * pitch + x + i] = quantize(fmaf(luma, 219.f / 255, 16.f));
            su += from_q14((b - luma) * 8829);
            sv += from_q14((r - luma) * 10404);
        }
    }
    unsigned char *uv = dst + (size_t(h) + y / 2) * pitch + x;
    uv[0] = compress_uv(su);
    uv[1] = compress_uv(sv);
}
