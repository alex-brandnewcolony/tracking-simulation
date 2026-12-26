// The fast one.
//
// The GPU is launched once for thousands of turns. The particles are shared out between the processors on the chip (170 on
// an RTX 5090) and live in each processor's own memory for the whole launch; the graphics card's main memory is only used
// to bring them in and take them home. Once a turn the processors have to agree on the shape of the bunch, so each adds
// its own histogram to a shared one. That is the only thing they ever say to each other.
//
// How does a processor know that everybody has added theirs? It adds up the bins. If they come to the number of particles
// in the bunch, all of them are in. The 2009 program had a kernel, hist_normalise, that added up the bins every turn and
// always got the number of particles. Here that sum is what holds the whole thing together.
#include "common.h"

constexpr int THREADS = 512;                    // threads on each processor
constexpr int PIECE_GAP = 1056;                 // the shared histogram is kept in 16 pieces, this many bytes apart, so that
constexpr int HISTOGRAM_BYTES = 16 * PIECE_GAP; // the processors do not all queue for the same bit of memory

__constant__ float WAKE[BINS];                  // wake force from one bin of charge on the bin that many places away

// Positions are held in units of histogram bins from the edge of the grid, which saves converting every turn.
struct Params {
    float phase_per_bin, phase_at_edge, rf[6];  // RF kick: sine series in the phase, voltage already multiplied in
    float loss, quantum, drift;                 // synchrotron radiation, quantum emission, bins moved per unit of energy deviation
    float edge, bins_per_metre, wake_kick;
    int particles, room; unsigned key;
};
struct Outcome { int lowest, highest; unsigned at_edge, gave_up; };

template <int V> struct Int { static constexpr int value = V; };

// xoshiro128++ (Blackman and Vigna): one stream per thread, and its state never leaves the registers
struct Random {
    unsigned a, b, c, d;
    __device__ unsigned next() { unsigned s = a + d, r = ((s << 7) | (s >> 25)) + a, t = b << 9; c ^= a; d ^= b; b ^= c; a ^= d; c ^= t; d = (d << 11) | (d >> 21); return r; }
};

template <class T> __device__ T sum_of_32(T v) { for (int o = 16; o; o >>= 1) v += __shfl_down_sync(~0u, v, o); return v; }

__global__ void track(const float2* __restrict__ home, float2* __restrict__ out, char* histograms, double* statistics, Outcome* outcome, int first_turn, int turns, Params p)
{
    extern __shared__ char pool[];
    __shared__ unsigned mine[BINS], subtotal[8];                    // this processor's own histogram
    __shared__ float2 force[BINS];                                  // wake force at each bin, and its slope to the next
    __shared__ float sums[THREADS / 32][5], part[4][BINS / 2], coarse[BINS / 2];
    __shared__ float4 density4[BINS + 3];                           // density of bins i, i+1, i+2, i+3 together, so that one read fetches four
    float4* const D = density4 + 3; float* const D1 = (float*)D;
    float2* const P = (float2*)pool;                                // the particles: position, energy deviation
    float2* const noise2 = (float2*)(pool + 8 * p.room); const float* const noise = (const float*)noise2;

    const int id = threadIdx.x, lane = id & 31, warp = id >> 5, processor = blockIdx.x, processors = gridDim.x;
    const int each = p.particles / processors, spare = p.particles % processors;
    const int count = each + (processor < spare), base = processor * each + (processor < spare ? processor : spare);
    if (outcome->gave_up) return;

    for (int i = id; i < count; i += THREADS) { float2 v = home[base + i]; v.x = (v.x - p.edge) * p.bins_per_metre; P[i] = v; }
    if (id < BINS) mine[id] = 0;
    for (int i = id; i < BINS + 3; i += THREADS) density4[i] = make_float4(0, 0, 0, 0);
    Random rng; { unsigned c[4] = {(unsigned)id, (unsigned)processor, (unsigned)first_turn, 1u}; philox(c, p.key, 0x5eedu); rng.a = c[0] | 1u; rng.b = c[1]; rng.c = c[2]; rng.d = c[3]; }

    // --- the physics of one particle ---
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0;
    auto wake_kick = [&](float x, float& d) {                       // ends a turn: the wake, then the statistics
        float y = fminf(fmaxf(x - 0.5f, 0.f), BINS - 1.f); int j = (int)y; float2 f = force[j];
        float k = f.x + (y - j) * f.y; d += k;
        s0 += x; s1 += d; s2 += x * x; s3 += d * d; s4 += k;
    };
    auto rf_and_drift = [&](float& x, float& d, float z) {          // starts one: RF, radiation, quantum emission, drift; returns the new bin
        float a = x * p.phase_per_bin + p.phase_at_edge, y = a * a, e = 1.f + d;
        float rf = a * (p.rf[0] + y * (p.rf[1] + y * (p.rf[2] + y * (p.rf[3] + y * (p.rf[4] + y * p.rf[5])))));
        d = (d + rf) - e * (p.loss * e + z); x -= p.drift * d;
        return (int)fminf(fmaxf(x, 0.f), BINS - 0.5f);
    };
    auto move = [&](auto Finish) {                                  // all of this processor's particles, two at a time so that their waits overlap
        constexpr bool finish = decltype(Finish)::value; int i = id;
        for (; i + THREADS < count; i += 2 * THREADS) {
            float2 a = P[i], b = P[i + THREADS]; float za = noise[i], zb = noise[i + THREADS];
            if (finish) { wake_kick(a.x, a.y); wake_kick(b.x, b.y); }
            int ja = rf_and_drift(a.x, a.y, za), jb = rf_and_drift(b.x, b.y, zb);
            P[i] = a; P[i + THREADS] = b; atomicAdd(&mine[ja], 1u); atomicAdd(&mine[jb], 1u);
        }
        if (i < count) { float2 a = P[i]; float za = noise[i]; if (finish) wake_kick(a.x, a.y); int ja = rf_and_drift(a.x, a.y, za); P[i] = a; atomicAdd(&mine[ja], 1u); }
    };
    // --- the chores, done while the histogram is on its way ---
    auto pair = [&]() {                                             // two normal random numbers (Box-Muller)
        unsigned w = rng.next(); float u = ((w >> 16) + 0.5f) * 1.52587891e-5f, sn, cs;
        __sincosf((w & 0xffffu) * 9.58737992e-5f, &sn, &cs); float r = p.quantum * sqrtf(-2.0f * __logf(u)); return make_float2(r * cs, r * sn);
    };
    auto next_noise = [&]() {
        int q = id;
        for (; 2 * (q + THREADS) < count; q += 2 * THREADS) { float2 a = pair(), b = pair(); noise2[q] = a; noise2[q + THREADS] = b; }
        if (2 * q < count) noise2[q] = pair();
    };
    auto gather_statistics = [&]() {
        s0 = sum_of_32(s0); s1 = sum_of_32(s1); s2 = sum_of_32(s2); s3 = sum_of_32(s3); s4 = sum_of_32(s4);
        if (!lane) { float* q = sums[warp]; q[0] = s0; q[1] = s1; q[2] = s2; q[3] = s3; q[4] = s4; }
        s0 = s1 = s2 = s3 = s4 = 0;
    };
    auto send_statistics = [&](int t) { if (id < 5) { float s = 0; for (int w = 0; w < THREADS / 32; w++) s += sums[w][id]; atomicAdd(&statistics[5 * (size_t)(first_turn + t) + id], (double)s); } };

    unsigned long long before[2] = {0, 0};                          // the shared histograms are never cleared: remember what they said last time
    unsigned at_edge = 0; bool gave_up = false;
    next_noise(); __syncthreads();

    for (int t = 0; t < turns; t++) {
        // 1. move every particle and count it
        if (t) move(Int<1>{}); else move(Int<0>{});
        __syncthreads();

        // 2. add this processor's histogram to the shared one: 16 bits a bin, four bins to a number
        char* shared = histograms + (t & 1) * HISTOGRAM_BYTES;
        if (id < BINS / 4) {
            const unsigned* q = mine + 4 * id;
            unsigned long long four = (unsigned long long)(q[0] + (q[1] << 16)) + ((unsigned long long)(q[2] + (q[3] << 16)) << 32);
            atomicAdd((unsigned long long*)(shared + (id >> 2) * PIECE_GAP + (id & 3) * 8), four);
        }
        const int number = id >> 2, at = (number >> 2) * PIECE_GAP + (number & 3) * 8;
        auto look = [&]() { return id < BINS ? *(volatile unsigned long long*)(shared + at) : 0ull; };

        // 3. it takes about a thousand clock ticks to get there, so do something useful
        if (t + 1 < turns) next_noise();
        if (t) gather_statistics();
        unsigned long long seen = look();
        if (t) { __syncthreads(); send_statistics(t - 1); }

        // 4. is everybody's in? Add up the bins and see (hist_normalise, 2009)
        unsigned here = 0; const long long since = clock64();
        for (;;) {
            if (id < BINS) {
                here = (unsigned)((seen - before[t & 1]) >> (16 * (id & 3))) & 0xffffu;
                unsigned s = sum_of_32(here); if (!lane) subtotal[warp] = s;
                float q = (float)here; D1[4 * id] = q; D1[4 * (id - 1) + 1] = q; D1[4 * (id - 2) + 2] = q; D1[4 * (id - 3) + 3] = q;
            }
            __syncthreads();
            unsigned total = 0; for (int w = 0; w < 8; w++) total += subtotal[w];
            if (total == (unsigned)p.particles) break;
            bool late = id == 0 && clock64() - since > 300000000ll;  // about a tenth of a second: it is never going to add up, everybody out
            if (__syncthreads_or(late)) { gave_up = true; break; }
            seen = look();
        }
        if (gave_up) break;
        if (id < BINS) { before[t & 1] = seen; mine[id] = 0; if ((id == 0 || id == BINS - 1) && processor == 0) at_edge += here; }

        // 5. the wake force: density times wake, summed over all the charge ahead, at every other bin. The loop is unrolled so
        //    the wake becomes part of the instructions; four groups of threads take two slices of the wake each.
        if (id < 2 * BINS) {
            const int q = id & (BINS / 2 - 1), bin = 2 * q, group = id / (BINS / 2); float s = 0;
            auto slice = [&](auto From) {
                constexpr int from = decltype(From)::value; if ((bin & ~63) + from >= BINS) return;
#pragma unroll
                for (int m = from; m < from + 32; m += 4) {
                    float4 r = bin + m < BINS ? D[(bin + m) & (BINS - 1)] : make_float4(0, 0, 0, 0);
                    s += r.x * WAKE[m] + r.y * WAKE[m + 1] + (r.z * WAKE[m + 2] + r.w * WAKE[m + 3]);
                }
            };
            if (group == 0) { slice(Int<0>{}); slice(Int<224>{}); } else if (group == 1) { slice(Int<32>{}); slice(Int<192>{}); }
            else if (group == 2) { slice(Int<64>{}); slice(Int<160>{}); } else { slice(Int<96>{}); slice(Int<128>{}); }
            part[group][q] = s;
        }
        __syncthreads();
        if (id < BINS / 2) coarse[id] = p.wake_kick * (part[0][id] + part[1][id] + part[2][id] + part[3][id]);
        __syncthreads();
        if (id < BINS) {                                            // a cubic through the neighbours fills in the bins between
            auto c = [&](int i) { return coarse[i < 0 ? 0 : (i > BINS / 2 - 1 ? BINS / 2 - 1 : i)]; };
            const int a = id >> 1; float f0 = c(a), f1 = c(a + 1), half = 0.5625f * (f0 + f1) - 0.0625f * (c(a - 1) + c(a + 2));
            force[id] = id & 1 ? make_float2(half, f1 - half) : make_float2(f0, half - f0);
        }
        __syncthreads();
    }

    if (!gave_up) { for (int i = id; i < count; i += THREADS) wake_kick(P[i].x, P[i].y); gather_statistics(); __syncthreads(); send_statistics(turns - 1); }
    float low = 1e10f, high = -1e10f;
    for (int i = id; i < count; i += THREADS) { float2 v = P[i]; v.x = v.x / p.bins_per_metre + p.edge; out[base + i] = v; low = fminf(low, v.x); high = fmaxf(high, v.x); }
    atomicMin(&outcome->lowest, as_sortable(low)); atomicMax(&outcome->highest, as_sortable(high));
    if (at_edge) atomicAdd(&outcome->at_edge, at_edge);
    if (gave_up) atomicAdd(&outcome->gave_up, 1u);
}

int main(int argc, char** argv)
{
    const Options o(argc, argv, false); const Ring ring; const Wake wake(o.wake); philox_self_check();
    const int n = o.particles, turns = o.turns;

    int processors, room_each, cooperative;
    CHECK(cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, 0));
    CHECK(cudaDeviceGetAttribute(&room_each, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
    CHECK(cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, 0));
    if (!cooperative) die("this GPU cannot promise to run every processor at once; use build/simple instead");
    cudaFuncAttributes fixed; CHECK(cudaFuncGetAttributes(&fixed, track));
    const int room = ((n + processors - 1) / processors + 1) & ~1, bytes = 12 * room;       // particles, and half as much again for the noise
    if (bytes + fixed.sharedSizeBytes > (size_t)room_each)
        die("too many particles to live on this chip: it has room for about " + std::to_string((long long)((room_each - fixed.sharedSizeBytes) / 12 * processors)) + ". build/simple takes as many as fit on the card");
    CHECK(cudaFuncSetAttribute(track, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));

    float2 *home, *out; char* histograms; double* statistics; Outcome* outcome;
    CHECK(cudaMalloc(&home, 8ll * n)); CHECK(cudaMalloc(&out, 8ll * n)); CHECK(cudaMalloc(&histograms, 2 * HISTOGRAM_BYTES));
    CHECK(cudaMalloc(&statistics, 40ll * turns)); CHECK(cudaMalloc(&outcome, sizeof(Outcome)));
    const int longest = n > 262144 ? 8192 : 16384;                  // turns in one launch: about 30 ms on a 5090, so that a desktop on the same card stays usable
    Report report(o);

    for (size_t which = 0; which < o.populations.size(); which++) {
        const double N = o.populations[which];
        std::vector<float> position, energy; natural_bunch(ring, n, o.seed, position, energy);
        std::vector<float2> both(n); for (int i = 0; i < n; i++) both[i] = make_float2(position[i], energy[i]);
        float low = *std::min_element(position.begin(), position.end()), high = *std::max_element(position.begin(), position.end());
        CHECK(cudaMemcpy(home, both.data(), 8ll * n, cudaMemcpyHostToDevice)); CHECK(cudaMemset(statistics, 0, 40ll * turns)); CHECK(cudaDeviceSynchronize());

        std::vector<double> edges(turns), widths(turns); double margin = 0.15, start = seconds(); int stretch = 256, redone = 0;
        for (int t = 0; t < turns;) {
            // fit the grid to the bunch, with some room to grow, and work out the wake for bins of that size
            stretch = std::min(stretch, turns - t);
            const double edge = low - margin * (high - low), bin = (1 + 2 * margin) * (high - low) / BINS;
            float table[BINS]; for (int m = 0; m < BINS; m++) table[m] = (float)((wake.upto((m + 0.5) * bin) - wake.upto((m - 0.5) * bin)) / bin);
            Params p;
            p.phase_per_bin = (float)(ring.wrf / ring.c * bin); p.phase_at_edge = (float)(ring.wrf / ring.c * (edge + ring.centre));
            const double divide[6] = {1, -6, -20, -42, -72, -110}; double v = ring.Vrf; for (int i = 0; i < 6; i++) p.rf[i] = (float)(v /= divide[i]);
            p.loss = (float)ring.u0; p.quantum = (float)ring.quantum; p.drift = (float)(ring.I1 / bin);
            p.edge = (float)edge; p.bins_per_metre = (float)(1 / bin); p.wake_kick = (float)(-ring.kick(N) / n);
            p.particles = n; p.room = room; p.key = o.seed * 7919u + (unsigned)which;
            Outcome r = {0x7fffffff, (int)0x80000000, 0, 0};
            CHECK(cudaMemcpy(outcome, &r, sizeof r, cudaMemcpyHostToDevice)); CHECK(cudaMemcpyToSymbol(WAKE, table, sizeof table)); CHECK(cudaMemset(histograms, 0, 2 * HISTOGRAM_BYTES));

            void* args[] = {&home, &out, &histograms, &statistics, &outcome, &t, &stretch, &p};
            CHECK(cudaLaunchCooperativeKernel((const void*)track, dim3(processors), dim3(THREADS), args, bytes, 0));     // promises they all run at once
            CHECK(cudaMemcpy(&r, outcome, sizeof r, cudaMemcpyDeviceToHost));

            const float new_low = host_from_sortable(r.lowest), new_high = host_from_sortable(r.highest);
            if (r.gave_up || r.at_edge > 1e-6 * n * stretch + 4 || !(new_high - new_low < 1.f)) {
                // the bunch outgrew the grid. Those turns do not count: go back and do them again with more room
                if (++redone > 200 || margin > 8) die("cannot keep the bunch on the grid: it is probably being lost from the RF bucket");
                CHECK(cudaMemset(statistics + 5 * (size_t)t, 0, 40ll * stretch)); margin *= 1.4; stretch = std::max(32, stretch / 2); continue;
            }
            std::fill(edges.begin() + t, edges.begin() + t + stretch, edge); std::fill(widths.begin() + t, widths.begin() + t + stretch, bin);
            low = new_low; high = new_high; std::swap(home, out); t += stretch; stretch = std::min(2 * stretch, longest); margin = std::max(0.15, 0.93 * margin);
        }
        const double took = seconds() - start;

        std::vector<double> s(5 * (size_t)turns); CHECK(cudaMemcpy(s.data(), statistics, 40ll * turns, cudaMemcpyDeviceToHost));
        std::vector<Turn> history(turns);
        for (int i = 0; i < turns; i++) {
            const double *q = &s[5 * (size_t)i], x = q[0] / n, d = q[1] / n;
            history[i] = {ring.centre + edges[i] + x * widths[i], d, widths[i] * sqrt(q[2] / n - x * x), sqrt(q[3] / n - d * d), q[4] / n};
        }
        CHECK(cudaMemcpy(both.data(), home, 8ll * n, cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; i++) { position[i] = (float)(both[i].x + ring.centre); energy[i] = both[i].y; }
        report.add(N, history, took, position, energy);
    }
}
