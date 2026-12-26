// Stands in for original/src/main.cpp, which was half way through being rewritten when the work stopped: the lines that load
// the wake field are commented out, so it hands the GPU a pointer to nowhere. This loads the table, calls the original
// runTest() and prints the averages of the last 300 turns, as the original main() does.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "parameters.h"
extern "C" void runTest(float*, int, float*, float*, float*, float*, float);

int main(int argc, char** argv)
{
    if (argc < 4) { fprintf(stderr, "%s WAKE_FILE OUTPUT_FOLDER_OR_- POPULATION [POPULATION ...]\n", argv[0]); return 1; }
    std::vector<float> z, w; double a, b; FILE* f = fopen(argv[1], "r"); if (!f) { perror(argv[1]); return 1; }
    while (fscanf(f, "%lf %lf", &a, &b) == 2) { z.push_back(a); w.push_back(b); } fclose(f);
    const int lines = z.size(); z.insert(z.end(), w.begin(), w.end());
    std::vector<float> shape(2 * NUM_BINS), ct(particle_size), dp(particle_size), s(5 * (size_t)iterations);
    fprintf(stderr, "%d particles, %d turns\n", (int)particle_size, (int)iterations);
    printf("population,centre_m,length_m,energy_spread,mean_kick,turns_per_second\n");
    for (int i = 3; i < argc; i++) {
        const auto start = std::chrono::steady_clock::now(); if (!freopen("/dev/null", "w", stderr)) return 1;
        fflush(stdout); FILE* keep = stdout; stdout = stderr;                     // the original prints its progress every turn
        runTest(z.data(), lines, shape.data(), ct.data(), dp.data(), s.data(), (float)atof(argv[i]));
        stdout = keep;
        const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); double m[5] = {0}; const int last = iterations < 300 ? iterations : 300;
        for (int t = iterations - last; t < iterations; t++) for (int k = 0; k < 5; k++) m[k] += s[5 * (size_t)t + k] / last;
        printf("%.6e,%.8f,%.8f,%.8f,%.6e,%.0f\n", atof(argv[i]), m[0], m[2], m[3], m[4], iterations / took); fflush(stdout);
        if (argv[2][0] != '-') { char name[400]; snprintf(name, sizeof name, "%s/original_turns_%.3e.f32", argv[2], atof(argv[i])); f = fopen(name, "wb"); if (!f) { perror(name); return 1; } fwrite(s.data(), 4, s.size(), f); fclose(f); }
    }
}
