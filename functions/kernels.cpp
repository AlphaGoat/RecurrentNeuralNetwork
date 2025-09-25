/*
    Kernels for various mathematical operations written in Cuda.

    Author: Peter Thomas
    Date: 24 September 2025
*/
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <iostream>


class CudaMatrix {
    public:
        float **elements;
        int num_rows;
        int num_cols;

        // Initialize Cuda matrix
        CudaMatrix(float **cpuMatrix, int n_rows, int n_cols) : num_rows(n_rows), num_cols(n_cols) {
            for (int i = 0; i < n_rows; i++) {
                cudaMallocManaged(&elements[i], n_cols * sizeof(float));
            }

            for (int i = 0; i < n_rows; i++) {
                for (int j = 0; j < n_cols; j ++) {
                    elements[i][j] = cpuMatrix[i][j];
                }
            }
        }
}


__global__ void MatAdd(float **A, float **B, float **C, int num_rows, int num_cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < num_rows && col < num_cols) {
        C[row][col] = A[row][col] + B[row][col];
    }
}


__global__ void MatMul(float **A, float **B, float **C, int n, int m) {
    // Get the i and j indices of output entry for this thread
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    // Multiply elements of ith row for matrtix A and jth col for matrix B and sum results
    float elem = 0.0;
    for (int k = 0; k < m; k++) {
        elem += A[i][m] * B[m][j];
    }

    // Insert element into matrix C (output matrix)
    C[i][j] = elem;
}

