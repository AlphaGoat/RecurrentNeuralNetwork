/*
    Kernels for various mathematical operations written in Cuda.

    Author: Peter Thomas
    Date: 24 September 2025
*/
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <iostream>

__global__ void MatAdd(float** A, float** B, float** C, int num_rows, int num_cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < num_rows && col < num_cols) {
        C[row][col] = A[row][col] + B[row][col];
    }
}