#pragma once

#include "dataset.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace km {

// Squared Euclidean distance between two d-dimensional vectors.
inline double sq_dist(const double* __restrict a, const double* __restrict b, std::size_t d) noexcept {
    double sum = 0.0;
#ifdef _OPENMP
#pragma omp simd reduction(+ : sum)
#endif
    for (std::size_t j = 0; j < d; ++j) {
        const double diff = a[j] - b[j];
        sum += diff * diff;
    }
    return sum;
}

struct SeedingResult {
    std::vector<double> centers; // Flat row-major k * d
    double seeding_time_ms = 0.0;
    std::uint64_t distance_evals = 0;
    std::size_t num_candidates = 0; // Useful for k-means|| diagnostics
};

struct RunResult {
    std::string dataset;
    std::string algorithm;
    std::string lloyd_variant;
    std::size_t n = 0;
    std::size_t d = 0;
    std::size_t k = 0;
    std::uint64_t seed = 0;
    int threads = 1;
    int rounds = 0;
    double oversampling = 0.0;

    double seeding_time_ms = 0.0;
    double lloyd_time_ms = 0.0;
    double total_time_ms = 0.0;

    double initial_sse = 0.0;
    double final_sse = 0.0;
    std::size_t iterations = 0;
    std::uint64_t seeding_dist_evals = 0;
    std::uint64_t lloyd_dist_evals = 0;
    std::uint64_t total_dist_evals = 0;
    std::size_t num_candidates = 0;
    std::uint64_t peak_memory_kb = 0;
};

// Computes exact SSE for a given set of centers (k * d flat array).
inline double compute_sse(const Dataset& ds, const std::vector<double>& centers, std::size_t k) {
    double total = 0.0;
    for (std::size_t i = 0; i < ds.n; ++i) {
        const double* x = ds.point(i);
        double best = std::numeric_limits<double>::infinity();
        for (std::size_t c = 0; c < k; ++c) {
            const double dist = sq_dist(x, centers.data() + c * ds.d, ds.d);
            if (dist < best) best = dist;
        }
        total += best;
    }
    return total;
}

} // namespace km
