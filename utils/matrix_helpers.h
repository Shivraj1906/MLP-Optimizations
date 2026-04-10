#pragma once

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float *matrix_alloc_zeros(size_t rows, size_t cols) {
    size_t count = rows * cols;
    return (float *)calloc(count, sizeof(float));
}

static inline void matrix_fill_zeros(float *matrix, size_t rows, size_t cols) {
    memset(matrix, 0, rows * cols * sizeof(float));
}

static inline uint64_t matrix_rng_next(uint64_t *state) {
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

static inline float *matrix_alloc_random(size_t rows, size_t cols, uint64_t seed) {
    size_t count = rows * cols;
    float *matrix = (float *)malloc(count * sizeof(float));
    if (!matrix) return NULL;

    uint64_t state = seed ? seed : 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < count; ++i) {
        uint64_t r = matrix_rng_next(&state);
        matrix[i] = (float)((r >> 40) * (1.0f / 16777215.0f));
    }
    return matrix;
}

static inline void matrix_fill_random(float *matrix, size_t rows, size_t cols, uint64_t seed) {
    size_t count = rows * cols;
    uint64_t state = seed ? seed : 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < count; ++i) {
        uint64_t r = matrix_rng_next(&state);
        matrix[i] = (float)((r >> 40) * (1.0f / 16777215.0f));
    }
}
