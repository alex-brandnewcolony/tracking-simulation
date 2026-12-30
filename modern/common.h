// Shared by both programs: the machine, the wake field table, the command line and the output files.
#pragma once
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <sys/stat.h>
#include <cuda_runtime.h>

#define CHECK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

inline double seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
inline void die(const std::string& why) { fprintf(stderr, "%s\n", why.c_str()); exit(1); }

constexpr int BINS = 256;                       // bins in the bunch histogram, as in 2009

// The ILC damping ring lattice, as original/src/cuda.cu has it. One "turn" of this program, like one turn of the
// 2009 program, is a twelfth of a revolution: the ring is split into `divisions` equal parts.
struct Ring {
    const double pi = 3.14159265358979323846, c = 299792458., electron_radius = 2.8179409e-15, Cq = 3.832e-13;
    const double GeV = 1e9, Cg = 8.846e-5 / (GeV * GeV * GeV);
    const double divisions = 12, circumference = 6476.440, bpms = 690;
    const double E0 = 5.0 * GeV, gamma = E0 / 511e3;
    const double Vrf = 21.110e6 / E0 / divisions, wrf = 650e6 * 2 * pi, length = circumference / divisions;
    const double I1 = 1.1181 / divisions, I2 = 1.1698 / divisions, I3 = 0.10291 / divisions, I4 = 2.6871e-4 / divisions;
    const double u0 = Cg / 2 / pi * E0 * E0 * E0 * I2;                              // energy lost to synchrotron radiation
    const double quantum = gamma * sqrt(2 * Cq * u0 * I3 / (I2 - I4));              // random kick from quantum emission
    const double centre = c / wrf * asin(u0 / Vrf);                                 // synchronous position
    const double spread = sqrt(Cq * gamma * gamma * I3 / (2 + I4 / I2) / I2);       // natural energy spread
    const double tune = sqrt(wrf * c * I1 * sqrt(Vrf * Vrf - u0 * u0)) / length;
    const double sigma = c * I1 * spread / tune / length;                           // natural bunch length
    // energy kick = -kick(N) * integral of density * wake
    double kick(double electrons) const { return electrons * length / gamma * electron_radius * bpms / circumference; }
};

// Wake field table: two columns, distance behind the source (metres, evenly spaced from zero) and wake.
struct Wake {
    std::vector<double> value, integral;
    double step = 0;
    explicit Wake(const std::string& path) {
        FILE* f = fopen(path.c_str(), "r");
        if (!f) die("cannot open the wake field file " + path + " (run from the top folder, or give --wake FILE)");
        std::vector<double> z; double a, b;
        while (fscanf(f, "%lf %lf", &a, &b) == 2) { z.push_back(a); value.push_back(b); }
        fclose(f);
        if (z.size() < 2) die(path + ": expected two columns of numbers");
        step = z.back() / (z.size() - 1);
        for (size_t i = 0; i < z.size(); i++)
            if (fabs(z[i] - i * step) > 1e-3 * step) die(path + ": the first column must start at 0 and be evenly spaced");
        integral.assign(z.size(), 0.0);
        for (size_t i = 1; i < z.size(); i++) integral[i] = integral[i - 1] + 0.5 * step * (value[i] + value[i - 1]);
    }
    // integral of the wake from the source to a distance u behind it
    double upto(double u) const {
        if (u <= 0) return 0;
        double x = u / step; size_t i = (size_t)x;
        if (i + 1 >= value.size()) return integral.back();
        double r = x - i;
        return integral[i] + step * (value[i] * r + 0.5 * (value[i + 1] - value[i]) * r * r);
    }
};

struct Options {
    std::string wake = "original/data/wakefield.dat", out, start;
    int particles = 65536, turns = 12000, average = 300, frames = 0, tracers = 0;
    unsigned seed = 1;
    bool random2009 = false, save_particles = false;
    std::vector<double> populations;

    static void help(const char* me, bool is_simple) {
        printf("Longitudinal tracking of one electron bunch in the ILC damping ring.\n\n"
               "  %s [options]\n\n"
               "  --population N [N ...]   electrons in the bunch, e.g. 1e11 (default 1e11)\n"
               "  --scan FROM TO STEP      a range of populations instead\n"
               "  --particles N            macroparticles (default 65536)\n"
               "  --turns N                turns to track, 12 to a revolution (default 12000)\n"
               "  --average N              report the average of the last N turns (default 300)\n"
               "  --wake FILE              wake field table (default original/data/wakefield.dat)\n"
               "  --out FOLDER             write summary.csv and one turns_N.csv per population\n"
               "  --save-particles         with --out: also particles_N.f32 (all positions, then all energy deviations)\n"
               "  --seed N                 random seed (default 1)\n", me);
        if (is_simple) printf("  --random-2009            use the 2009 program's random numbers, to compare turn by turn\n"
                            "  --start FILE             read the initial bunch in --save-particles format\n"
                            "  --frames EVERY           with --out: frames_N.u32, 384 x 384 counts at turn 0, EVERY, ...\n"
                            "  --tracers K              with --frames: also tracers_N.f32, first K particles per frame\n");
    }
    Options(int argc, char** argv, bool is_simple) {
        auto number = [&](int& i) { if (i + 1 >= argc) die(std::string(argv[i]) + " needs a value"); char* e; double v = strtod(argv[++i], &e);
                                    if (*e || e == argv[i]) die(std::string("not a number: ") + argv[i]); return v; };
        for (int i = 1; i < argc; i++) {
            std::string a = argv[i];
            if (a == "--help" || a == "-h") { help(argv[0], is_simple); exit(0); }
            else if (a == "--population") { populations.push_back(number(i)); while (i + 1 < argc && argv[i + 1][0] != '-') populations.push_back(number(i)); }
            else if (a == "--scan") { double from = number(i), to = number(i), by = number(i); if (by <= 0) die("--scan needs a positive step");
                                      for (int k = 0; from + k * by <= to * (1 + 1e-9); k++) populations.push_back(from + k * by); }
            else if (a == "--particles") particles = (int)number(i);
            else if (a == "--turns") turns = (int)number(i);
            else if (a == "--average") average = (int)number(i);
            else if (a == "--seed") seed = (unsigned)number(i);
            else if (a == "--wake" || a == "--out") { if (i + 1 >= argc) die(a + " needs a value"); (a == "--wake" ? wake : out) = argv[++i]; }
            else if (a == "--save-particles") save_particles = true;
            else if (a == "--random-2009" && is_simple) random2009 = true;
            else if (a == "--start" && is_simple) {
                if (++i == argc || !argv[i][0]) die("--start needs a file");
                start = argv[i];
            }
            else if ((a == "--frames" || a == "--tracers") && is_simple) {
                double every = number(i);
                if (!(every >= 1 && every <= INT_MAX && every == floor(every))) die(a + " needs a positive integer");
                (a == "--frames" ? frames : tracers) = (int)every;
            }
            else die("unknown option " + a + " (try --help)");
        }
        if (populations.empty()) populations.push_back(1e11);
        if (particles < 1024 || turns < 1) die("need at least 1024 particles and 1 turn");
        if (frames && out.empty()) die("--frames needs --out FOLDER");
        if (tracers && (!frames || tracers > particles)) die("--tracers needs --frames and at most --particles tracers");
        if (random2009 && !start.empty()) die("--random-2009 supplies its own starting bunch");
        average = std::max(1, std::min(average, turns));
        if (!out.empty()) mkdir(out.c_str(), 0777);
    }
};

// The five numbers the 2009 program recorded every turn.
struct Turn { double centre, energy, length, spread, kick; };

class Report {
    const Options& o; FILE* summary = nullptr;
public:
    explicit Report(const Options& opt) : o(opt) {
        printf("%d particles, %d turns, averages over the last %d\n\n", o.particles, o.turns, o.average);
        printf("  population   centre (mm)   length (mm)   energy spread   turns a second\n");
        if (!o.out.empty()) { summary = fopen((o.out + "/summary.csv").c_str(), "w"); if (!summary) die("cannot write to " + o.out);
                              fprintf(summary, "population,centre_m,length_m,energy_spread,mean_kick,turns_per_second\n"); }
    }
    ~Report() { if (summary) fclose(summary); }
    void add(double N, const std::vector<Turn>& t, double took, const std::vector<float>& position, const std::vector<float>& energy) {
        Turn m{0, 0, 0, 0, 0};
        for (size_t i = t.size() - o.average; i < t.size(); i++) { m.centre += t[i].centre / o.average; m.length += t[i].length / o.average;
            m.spread += t[i].spread / o.average; m.kick += t[i].kick / o.average; }
        printf("  %10.3e   %11.4f   %11.4f   %13.7f   %14.0f\n", N, m.centre * 1e3, m.length * 1e3, m.spread, t.size() / took); fflush(stdout);
        if (!summary) return;
        fprintf(summary, "%.6e,%.8f,%.8f,%.8f,%.6e,%.0f\n", N, m.centre, m.length, m.spread, m.kick, t.size() / took); fflush(summary);
        char name[64]; snprintf(name, sizeof name, "/turns_%.3e.csv", N);
        FILE* f = fopen((o.out + name).c_str(), "w"); if (!f) die("cannot write to " + o.out);
        fprintf(f, "turn,centre_m,mean_energy_deviation,length_m,energy_spread,mean_kick\n");
        for (size_t i = 0; i < t.size(); i++) fprintf(f, "%zu,%.8f,%.6e,%.8f,%.8f,%.6e\n", i, t[i].centre, t[i].energy, t[i].length, t[i].spread, t[i].kick);
        fclose(f);
        if (!o.save_particles) return;
        snprintf(name, sizeof name, "/particles_%.3e.f32", N);
        f = fopen((o.out + name).c_str(), "wb"); if (!f) die("cannot write to " + o.out);
        fwrite(position.data(), 4, position.size(), f); fwrite(energy.data(), 4, energy.size(), f); fclose(f);
    }
};

// ---- things the kernels share ----

// Philox4x32-10 (Salmon et al., SC11): turns a counter and a key into four random numbers, no state to carry about.
__host__ __device__ inline void philox(unsigned c[4], unsigned k0, unsigned k1) {
    for (int r = 0; r < 10; r++) {
        unsigned long long a = 0xD2511F53ull * c[0], b = 0xCD9E8D57ull * c[2];
        unsigned n0 = (unsigned)(b >> 32) ^ c[1] ^ k0, n1 = (unsigned)b, n2 = (unsigned)(a >> 32) ^ c[3] ^ k1, n3 = (unsigned)a;
        c[0] = n0; c[1] = n1; c[2] = n2; c[3] = n3; k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
    }
}
inline void philox_self_check() {
    unsigned c[4] = {0, 0, 0, 0}; philox(c, 0, 0);
    if (c[0] != 0x6627e8d5u || c[1] != 0xe169c58du || c[2] != 0xbc57ac4cu || c[3] != 0x9b00dbd8u) die("random number self-check failed");
}
// A bunch at its natural size, positions measured from the synchronous position.
inline void natural_bunch(const Ring& ring, int n, unsigned seed, std::vector<float>& position, std::vector<float>& energy) {
    position.resize(n); energy.resize(n);
    for (int i = 0; i < n; i++) {
        unsigned r[4] = {(unsigned)i, 0, 0, 0}; philox(r, seed, 2009u);
        double m = sqrt(-2 * log((r[0] + 0.5) / 4294967296.)), a = 2 * ring.pi * (r[1] / 4294967296.);
        position[i] = (float)(ring.sigma * m * cos(a)); energy[i] = (float)(ring.spread * m * sin(a));
    }
}
// Integers that sort the same way as the floats they come from, so that integer atomics can find a smallest and largest float.
__device__ inline int as_sortable(float f) { int i = __float_as_int(f); return i ^ ((i >> 31) & 0x7fffffff); }
__device__ inline float from_sortable(int i) { return __int_as_float(i ^ ((i >> 31) & 0x7fffffff)); }
inline float host_from_sortable(int i) { i ^= (i >> 31) & 0x7fffffff; float f; memcpy(&f, &i, 4); return f; }
inline int as_int(float f) { int i; memcpy(&i, &f, 4); return i ^ ((i >> 31) & 0x7fffffff); }
