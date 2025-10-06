/*
    Kernels for various mathematical operations written in Cuda.

    Author: Peter Thomas
    Date: 24 September 2025
*/
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <iostream>
#include <stdexcept>
#include <string>
#include "device.hpp"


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

        ~CudaMatrix() {
            for (int i = 0; i < this.num_rows, i++) {
                cudaFree(elements[i]);
            }
        }

        CudaMatrix matAdd(CudaMatrix *d_B) {
            // Confirm dimensions of matrices allow for addition
            if (this.num_rows != d_B->num_rows || this.num_cols != d_B->num_cols) {
                std::string err_msg = "Dimension error: matrix A (" + std::to_string(this.num_rows) + "," + std::to_string(this.num_cols) + ")";
                err_msg += " cannot be multiplied by matrix B (" + std::to_string(d_B->num_rows) + "," + std::to_string(d_B->num_cols) + ")\n" ;
                throw std::runtime_error(err_msg)
            }

            // temporarily allocate resources on CPU for CUDA matrix initialization
            float **c_elements; 
            for (int i = 0; i < num_rows; i++) {
                c_elements[i] = (float *) malloc(num_cols * sizeof(float));
            }

            CudaMatrix d_C = CudaMatrix(c_elements, num_rows, num_cols);

            // Perform matrix addition
            matAdd<<<numBlocks, threadsPerBlock>>>(elements, d_B->elements, d_C.elements, num_rows, num_cols);

            // Return matrix C
            return d_C;
        }

        CudaMatrix matMul(CudaMatrix *d_B) {
            // Confirm dimensions of matrix allow for matrix multiplication
            if (this.num_cols != d_B->num_rows) {
                std::string err_msg = "Dimension error: matrix A (" + std::to_string(this.num_rows) + "," + std::to_string(this.num_cols) + ")";
                err_msg += " cannot be multiplied by matrix B (" + std::to_string(d_B->num_rows) + "," + std::to_string(d_B->num_cols) + ")\n" ;
                throw std::runtime_error(err_msg)
            }

            // temporarily allocate resources on CPU for CUDA matrix initialization
            float **c_elements; 
            for (int i = 0; i < num_rows; i++) {
                c_elements[i] = (float *) malloc(sizeof(float) * num_cols);
            }

            CudaMatrix d_C = CudaMatrix(c_elements, num_rows, num_cols);

            // Perform matrix multiplication
            matMul<<<numBlocks, threadsPerBlock>>>(elements, d_B->elements, d_C->elements, num_cols, this.num_rows, d_B->num_cols)

        }
}


__global__ void matAdd(float **A, float **B, float **C, int num_rows, int num_cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < num_rows && col < num_cols) {
        C[row][col] = A[row][col] + B[row][col];
    }
}


__global__ void matMul(float **A, float **B, float **C, int n_rows_A, int n_cols_B, int m) {
    // Get the i and j indices of output entry for this thread
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    // Multiply elements of ith row for matrtix A and jth col for matrix B and sum results
    if (i < n_rows_A && j < n_cols_B) {
        float elem = 0.0;
        for (int k = 0; k < m; k++) {
            elem += A[i][m] * B[m][j];
        }
        // Insert element into matrix C (output matrix)
        C[i][j] = elem;
    }
}