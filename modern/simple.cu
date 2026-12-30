// The simple one: the same steps as the 2009 program, tidied into three kernels a turn instead of twenty-eight or more.
//
// Read this one first. It keeps the particles in the graphics card's memory, so it takes as many as will fit there and
// runs on more or less any CUDA card. With --random-2009 it also uses the 2009 program's starting bunch and random
// numbers, and then follows that program turn by turn (tools/check.py does the comparison).
#include "common.h"

constexpr int THREADS = 256;                    // threads in a block
constexpr int STEPS = 5300;                     // steps in the wake integral, as in 2009
constexpr int KEEP = 4096;                      // turns of histograms and extents kept, used round and round

struct Params { float Vrf, wave_number, I1, loss, quantum, wake_kick, wake_per_metre; int wake_lines; unsigned key; };

// The 2009 random numbers: Park and Miller's "minimal standard", one seed per particle, and the polar method.
__host__ __device__ float uniform2009(int& seed) {
    int s = seed ^ 123459876, k = s / 127773; s = 16807 * (s - k * 127773) - 2836 * k; if (s < 0) s += 2147483647;
    seed = s ^ 123459876; return (float)(1.0 / 2147483647) * (float)s;
}
__device__ float normal2009(int& seed) {
    float a, b, r; do { a = 2.f * uniform2009(seed) - 1.f; b = 2.f * uniform2009(seed) - 1.f; r = a * a + b * b; } while (r >= 1.f);
    return b * sqrtf(-2.f * logf(r) / r);
}
__device__ float normal(unsigned particle, unsigned turn, unsigned key) {
    unsigned r[4] = {particle, turn, 0, 0}; philox(r, key, 654321u);
    return sqrtf(-2.f * logf((r[1] + 0.5f) * 2.3283064e-10f)) * cospif(2.f * (r[0] * 2.3283064e-10f));
}

// 1. One pass over the particles. Ends the last turn (wake kick, statistics) and starts the next (RF, radiation, quantum
//    emission, drift), finding how far the bunch now extends.
template <bool FINISH, bool START, bool OLD>
__global__ void particles(float* __restrict__ ct, float* __restrict__ dp, int* __restrict__ seeds, const float* __restrict__ force,
                          const int* last, int* extent, double* statistics, int turn, int per_thread, float centre, Params p)
{
    __shared__ float shared[7][THREADS / 32];
    const int me = blockIdx.x * THREADS + threadIdx.x, stride = gridDim.x * THREADS;
    float edge = 0, per_bin = 0, amount = 0;
    if (FINISH) { edge = from_sortable(last[0]); float range = from_sortable(last[1]) - edge; per_bin = BINS / range; amount = -(range / STEPS) * p.wake_kick; }
    float s[5] = {0, 0, 0, 0, 0}, low = 1e10f, high = 1e-10f;
    for (int j = 0; j < per_thread; j++) {
        const int i = me + j * stride; float c = ct[i], d = dp[i];
        if (FINISH) {
            float x = (c - edge) * per_bin; int b = (int)x; b = b < 0 ? 0 : (b > BINS - 1 ? BINS - 1 : b);
            float f = b == BINS - 1 ? force[b] : force[b] + (x - b) * (force[b + 1] - force[b]), k = amount * f; d += k;
            float q = c - centre; s[0] += q; s[1] += d; s[2] += q * q; s[3] += d * d; s[4] += k;
        }
        if (START) {
            float g; if (OLD) { int seed = seeds[i]; g = normal2009(seed); seeds[i] = seed; } else g = normal(i, turn, p.key);
            float e = 1.f + d; d += p.Vrf * sinf(p.wave_number * c) - p.loss * e * e - g * p.quantum * e; c -= p.I1 * d;
            ct[i] = c; low = fminf(low, c); high = fmaxf(high, c);
        }
        dp[i] = d;
    }
    // add up over the block, then over the bunch
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, id = threadIdx.x;
    for (int o = 16; o; o >>= 1) {
        for (int q = 0; q < 5; q++) s[q] += __shfl_down_sync(~0u, s[q], o);
        low = fminf(low, __shfl_down_sync(~0u, low, o)); high = fmaxf(high, __shfl_down_sync(~0u, high, o));
    }
    if (!lane) { for (int q = 0; q < 5; q++) shared[q][warp] = s[q]; shared[5][warp] = low; shared[6][warp] = high; }
    __syncthreads();
    if (FINISH && id < 5) { float t = 0; for (int w = 0; w < THREADS / 32; w++) t += shared[id][w]; atomicAdd(&statistics[5 * (size_t)(turn - 1) + id], (double)t); }
    if (START && id == 5) { float t = shared[5][0]; for (int w = 1; w < THREADS / 32; w++) t = fminf(t, shared[5][w]); atomicMin(&extent[0], as_sortable(t)); }
    if (START && id == 6) { float t = shared[6][0]; for (int w = 1; w < THREADS / 32; w++) t = fmaxf(t, shared[6][w]); atomicMax(&extent[1], as_sortable(t)); }
}

// 2. The histogram. Each block counts in its own fast memory, then adds its 256 totals to the answer.
__global__ void histogram(const float* __restrict__ ct, const int* __restrict__ extent, int* bins, int per_thread)
{
    __shared__ int h[BINS];
    h[threadIdx.x] = 0; __syncthreads();
    const float low = from_sortable(extent[0]), width = (from_sortable(extent[1]) - low) / BINS; const int offset = (int)(low / width);
    const int me = blockIdx.x * THREADS + threadIdx.x, stride = gridDim.x * THREADS;
    for (int j = 0; j < per_thread; j++) { int b = (int)(ct[me + j * stride] / width) - offset; b = b < 0 ? 0 : (b > BINS - 1 ? BINS - 1 : b); atomicAdd(&h[b], 1); }
    __syncthreads();
    if (h[threadIdx.x]) atomicAdd(&bins[threadIdx.x], h[threadIdx.x]);
}

// 3. The wake force at each bin: density times wake, over all the charge ahead. One block per bin, 5300 steps as in 2009.
//    The histogram and the wake table are both evenly spaced, so the right entry can be worked out instead of searched for.
__global__ void wake_force(const int* __restrict__ bins, const int* __restrict__ extent, const float* __restrict__ wake, float* __restrict__ force, int n, float per_metre, Params p)
{
    __shared__ float shared[THREADS];
    const int bin = blockIdx.x, id = threadIdx.x; const float range = from_sortable(extent[1]) - from_sortable(extent[0]); float sum = 0;
    for (int i = id; i < STEPS; i += THREADS) {
        const int u = i * BINS, ahead = u - bin * STEPS; if (ahead < 0) continue;
        const int b = u / STEPS; const float r = (float)(u - b * STEPS) / STEPS, c0 = bins[b], density = b == BINS - 1 ? c0 : c0 + r * ((float)bins[b + 1] - c0);
        const float x = range * ((float)ahead / (float)(BINS * STEPS)) * p.wake_per_metre; const int k = (int)x; if (k >= p.wake_lines - 1) continue;
        sum += density * (wake[k] + (x - k) * (wake[k + 1] - wake[k]));
    }
    shared[id] = sum; __syncthreads();
    for (int s = THREADS / 2; s; s >>= 1) { if (id < s) shared[id] += shared[id + s]; __syncthreads(); }
    if (!id) force[bin] = shared[0] / ((float)n * (range / BINS)) * per_metre;
}

template <class T> T* on_gpu(const std::vector<T>& v) { T* p; CHECK(cudaMalloc(&p, v.size() * sizeof(T))); CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }

// The 2009 program's starting bunch and seeds
void bunch2009(const Ring& ring, int n, std::vector<float>& position, std::vector<float>& energy, std::vector<int>& seeds)
{
    int seed = 654321; bool fresh = true; float kept = 0;
    auto normal = [&]() { if (!fresh) { fresh = true; return kept; }
        float a, b, r; do { a = (float)(2.0 * uniform2009(seed) - 1.0); b = (float)(2.0 * uniform2009(seed) - 1.0); r = a * a + b * b; } while (r >= 1);
        float f = (float)sqrt(-2.0 * log(r) / r); kept = a * f; fresh = false; return b * f; };
    for (float& x : position) x = (float)ring.centre + (float)ring.sigma * normal();
    for (float& d : energy) d = (float)ring.spread * normal();
    for (int& s : seeds) s = (int)(uniform2009(seed) * 1000000);
}

// As in --save-particles: absolute positions in metres, then relative energy deviations.
void read_bunch(const std::string& path, std::vector<float>& position, std::vector<float>& energy)
{
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) die("cannot open " + path);
    for (auto* v : {&position, &energy}) {
        if (fread(v->data(), sizeof(float), v->size(), f) != v->size()) die(path + ": too few particles or incomplete file");
        for (float x : *v) if (!std::isfinite(x)) die(path + ": non-finite particle coordinate");
    }
    if (fgetc(f) != EOF || ferror(f)) die(path + ": expected exactly two floats per particle");
    fclose(f);
}

// Same window as graphs/phase-space.png. Rows go from low to high energy, columns from -2 to 82 mm.
// Count only particles inside the window. Any missing tails can be measured from the frame total.
constexpr int SIDE = 384;
__global__ void phase_space(const float* ct, const float* dp, unsigned* counts)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int x = __float2int_rd((ct[i] + 0.002f) * (SIDE / 0.084f));
    int y = __float2int_rd((dp[i] + 0.0085f) * (SIDE / 0.017f));
    if ((unsigned)x < SIDE && (unsigned)y < SIDE) atomicAdd(&counts[y * SIDE + x], 1u);
}

int main(int argc, char** argv)
{
    const Options o(argc, argv, true); const Ring ring; const Wake wake(o.wake); philox_self_check();
    int blocks = o.particles / THREADS; if (blocks * THREADS != o.particles || (blocks & (blocks - 1))) die("simple needs a power of two particles, as the 2009 program did");
    while (blocks > 512) blocks /= 2;
    const int n = o.particles, turns = o.turns, per_thread = n / (blocks * THREADS);
    Report report(o);
    for (size_t which = 0; which < o.populations.size(); which++) {
        const double N = o.populations[which]; std::vector<float> position(n), energy(n); std::vector<int> seeds(n, 0);
        if (!o.start.empty()) read_bunch(o.start, position, energy);
        else if (o.random2009) bunch2009(ring, n, position, energy, seeds);
        else { natural_bunch(ring, n, o.seed, position, energy); for (float& x : position) x += (float)ring.centre; }
        float *ct = on_gpu(position), *dp = on_gpu(energy), *table = on_gpu(std::vector<float>(wake.value.begin(), wake.value.end())), *force = on_gpu(std::vector<float>(BINS, 0.f)); int* sd = on_gpu(seeds);
        std::vector<int> e(2 * KEEP); for (int i = 0; i < KEEP; i++) { e[2 * i] = as_int(1e10f); e[2 * i + 1] = as_int(1e-10f); }
        int *extents = on_gpu(e), *fresh = on_gpu(e), *bins = on_gpu(std::vector<int>((size_t)KEEP * BINS, 0)); double* statistics = on_gpu(std::vector<double>(5 * (size_t)turns, 0.0));
        Params p{(float)ring.Vrf, (float)(ring.wrf / ring.c), (float)ring.I1, (float)ring.u0, (float)ring.quantum, (float)(N * ring.length / ring.gamma * ring.electron_radius), (float)(1 / wake.step), (int)wake.value.size(), o.seed * 7919u + (unsigned)which};
        const float per_metre = (float)(ring.bpms / ring.circumference), centre = (float)ring.centre;
        FILE *movie = nullptr, *trails = nullptr;
        std::vector<unsigned> frame;
        unsigned* counts = nullptr;
        if (o.frames) {
            char name[64]; snprintf(name, sizeof name, "/frames_%.3e.u32", N);
            movie = fopen((o.out + name).c_str(), "wb");
            if (!movie) die("cannot write " + o.out + name);
            frame.resize(SIDE * SIDE);
            CHECK(cudaMalloc(&counts, frame.size() * sizeof(unsigned)));
            if (o.tracers) {
                snprintf(name, sizeof name, "/tracers_%.3e.f32", N);
                trails = fopen((o.out + name).c_str(), "wb");
                if (!trails) die("cannot write " + o.out + name);
            }
        }
        CHECK(cudaDeviceSynchronize()); const double start = seconds();
        for (int t = 0; t <= turns; t++) {
            const int slot = t % KEEP, *last = extents + 2 * ((t + KEEP - 1) % KEEP); int* now = extents + 2 * slot;
            if (t && slot % (KEEP / 2) == 0) {                      // clear the half we are about to reuse; the last turn is safe in the other half
                CHECK(cudaMemsetAsync(bins + (size_t)slot * BINS, 0, (size_t)KEEP / 2 * BINS * 4));
                CHECK(cudaMemcpyAsync(now, fresh, KEEP * 4, cudaMemcpyDeviceToDevice));
            }
            // Normally the wake kick is still pending between launches. Split the fused step on film turns
            // so frame t sees exactly the particles behind statistics row t-1. Frame zero is the input.
            const bool record = o.frames && t % o.frames == 0;
            if (t && (record || t == turns))
                particles<true, false, false><<<blocks, THREADS>>>(ct, dp, sd, force, last, now, statistics, t, per_thread, centre, p);
            if (record) {
                const size_t bytes = frame.size() * sizeof(unsigned);
                CHECK(cudaMemsetAsync(counts, 0, bytes));
                phase_space<<<n / THREADS, THREADS>>>(ct, dp, counts);
                CHECK(cudaMemcpy(frame.data(), counts, bytes, cudaMemcpyDeviceToHost));
                if (fwrite(frame.data(), 1, bytes, movie) != bytes) die("cannot write phase-space frame");
            }
            // Particle indices stay fixed throughout tracking. Each frame uses the same
            // layout as --save-particles, restricted to the first K macroparticles.
            if (record && trails) {
                const size_t bytes = o.tracers * sizeof(float);
                for (float* v : {ct, dp}) {
                    CHECK(cudaMemcpy(position.data(), v, bytes, cudaMemcpyDeviceToHost));
                    if (fwrite(position.data(), 1, bytes, trails) != bytes) die("cannot write tracer frame");
                }
            }
            if (t == turns) break;
            if (o.random2009) {
                if (t && !record) particles<true, true, true><<<blocks, THREADS>>>(ct, dp, sd, force, last, now, statistics, t, per_thread, centre, p);
                else              particles<false, true, true><<<blocks, THREADS>>>(ct, dp, sd, force, last, now, statistics, t, per_thread, centre, p);
            } else {
                if (t && !record) particles<true, true, false><<<blocks, THREADS>>>(ct, dp, sd, force, last, now, statistics, t, per_thread, centre, p);
                else              particles<false, true, false><<<blocks, THREADS>>>(ct, dp, sd, force, last, now, statistics, t, per_thread, centre, p);
            }
            histogram<<<blocks, THREADS>>>(ct, now, bins + (size_t)slot * BINS, per_thread);
            wake_force<<<BINS, THREADS>>>(bins + (size_t)slot * BINS, now, table, force, n, per_metre, p);
        }
        CHECK(cudaDeviceSynchronize()); const double took = seconds() - start; CHECK(cudaGetLastError());
        if (movie) {
            CHECK(cudaFree(counts));
            if (fclose(movie)) die("cannot finish writing phase-space frames");
            if (trails && fclose(trails)) die("cannot finish writing tracer frames");
        }
        std::vector<double> s(5 * (size_t)turns); CHECK(cudaMemcpy(s.data(), statistics, s.size() * 8, cudaMemcpyDeviceToHost)); std::vector<Turn> history(turns);
        for (int i = 0; i < turns; i++) { const double *q = &s[5 * (size_t)i], x = q[0] / n, d = q[1] / n; history[i] = {ring.centre + x, d, sqrt(q[2] / n - x * x), sqrt(q[3] / n - d * d), q[4] / n}; }
        CHECK(cudaMemcpy(position.data(), ct, 4ll * n, cudaMemcpyDeviceToHost)); CHECK(cudaMemcpy(energy.data(), dp, 4ll * n, cudaMemcpyDeviceToHost));
        for (void* q : {(void*)ct, (void*)dp, (void*)table, (void*)force, (void*)sd, (void*)extents, (void*)fresh, (void*)bins, (void*)statistics}) CHECK(cudaFree(q));
        report.add(N, history, took, position, energy);
    }
}
