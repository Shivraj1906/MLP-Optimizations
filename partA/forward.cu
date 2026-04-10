#include<stdio.h>
#include<cuda_runtime.h>

#include "../utils/matrix_helpers.h"

#define BLOCK_DIM 32

__global__
void tiled_matmul(float *A, float *B, float *C, int M, int N, int K) {
    int row = blockDim.y * blockIdx.y + threadIdx.y;
    int col = blockDim.x * blockIdx.x + threadIdx.x;

    __shared__ float tileA[BLOCK_DIM][BLOCK_DIM];
    __shared__ float tileB[BLOCK_DIM][BLOCK_DIM];

    float sum = 0.0;
    for (int i = 0; i < K; i += BLOCK_DIM) {
        tileA[threadIdx.y][threadIdx.x] = A[row * K + (i + threadIdx.x)];
        tileB[threadIdx.y][threadIdx.x] = B[(i + threadIdx.y) * N + col];
        __syncthreads();
        
        for (int j = 0; j < BLOCK_DIM; j++) {
            sum += tileA[threadIdx.y][j] * tileB[j][threadIdx.x];
        }
        __syncthreads();
    }
    C[row * N + col] = sum;
}

__global__
void reLU(float *A, float* B, int M, int N) {
    int row = blockDim.y * blockIdx.y + threadIdx.y;
    int col = blockDim.x * blockIdx.x + threadIdx.x;

    if (row < M && col < N)
        B[row * N + col] = fmaxf(0.0f, A[row * N + col]);
}

/**
 * X(N X B), W1, W2 (N X N)
 * Y = ReLU (W1 * X)
 * Z = W2 * Y
 */
void forward_pass(float* X, float* W1, float* W2, float* A1, float* Y, float* Z, int N, int B) {
    dim3 block = dim3(BLOCK_DIM, BLOCK_DIM);
    dim3 grid = dim3((B + BLOCK_DIM - 1) / BLOCK_DIM, (N + BLOCK_DIM - 1) / BLOCK_DIM);

    tiled_matmul<<<grid, block>>>(W1, X, A1, N, B, N); // A1 = W1 * X
    reLU<<<grid, block>>>(A1, Y, N, B); // Y = reLU(A1)
    tiled_matmul<<<grid, block>>>(W2, Y, Z, N, B, N); // Z = W2 * Y
}

int main(int argc, char** argv) {
    int N = (argc > 1) ? atoi(argv[1]) : 1024;
    int B = (argc > 2) ? atoi(argv[2]) : 1024;
    if (N <= 0 || B <= 0) {
        fprintf(stderr, "Usage: %s [N>0] [B>0]\n", argv[0]);
        return 1;
    }
    const size_t size_nb = (size_t)N * B * sizeof(float);
    const size_t size_nn = (size_t)N * N * sizeof(float);

    float *h_X = (float*)malloc(size_nb);
    float *h_W1 = matrix_alloc_random(N, N, 1ULL);
    float *h_W2 = matrix_alloc_random(N, N, 2ULL);
    float *h_Z = matrix_alloc_zeros(N, B);

    matrix_fill_random(h_X, N, B, 3ULL);

    float *d_X, *d_W1, *d_W2, *d_A1, *d_Y, *d_Z;
    cudaMalloc((void**)&d_X, size_nb);
    cudaMalloc((void**)&d_W1, size_nn);
    cudaMalloc((void**)&d_W2, size_nn);
    cudaMalloc((void**)&d_A1, size_nb);
    cudaMalloc((void**)&d_Y, size_nb);
    cudaMalloc((void**)&d_Z, size_nb);

    cudaMemcpy(d_X, h_X, size_nb, cudaMemcpyHostToDevice);
    cudaMemcpy(d_W1, h_W1, size_nn, cudaMemcpyHostToDevice);
    cudaMemcpy(d_W2, h_W2, size_nn, cudaMemcpyHostToDevice);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    forward_pass(d_X, d_W1, d_W2, d_A1, d_Y, d_Z, N, B);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float elapsed_ms = 0.0f;
    cudaEventElapsedTime(&elapsed_ms, start, stop);
    printf("%d,%d,%.3f\n", N, B, elapsed_ms);

    cudaMemcpy(h_Z, d_Z, size_nb, cudaMemcpyDeviceToHost);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaFree(d_X);
    cudaFree(d_W1);
    cudaFree(d_W2);
    cudaFree(d_A1);
    cudaFree(d_Y);
    cudaFree(d_Z);

    free(h_X);
    free(h_W1);
    free(h_W2);
    free(h_Z);

    return 0;
}
