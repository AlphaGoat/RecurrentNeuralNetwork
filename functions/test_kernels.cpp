#include <string>
#include "kernels.hpp"

#define N_THREADS 256


std::string formatMatrix(CudaMatrix *d_A) {
    // Return string that formats matrix entries for printing
    std::string out = "{";
    for (int i = 0; i < d_A->num_rows; i++) {
        out += "{";
        for (int j = 0; j < d_A->num_cols; i++) {
            out += std::to_string(d_A->elements[i][j]);
            if (j != d_A->num_cols - 1) {
                out += ", ";
            }
        }
        out += "}\n";
    }
    return out;
}

int main(void) {

    // Test matrix addition
    float A[2][3] = {
        {1.0, 2.0, 3.0},
        {4.0, 5.0, 6.0}
    };

    float B[2][3] = {
        {7.0, 8.0, 9.0},
        {10.0, 11.0, 12.0}
    };

    // Initialize Cuda Matrices
    CudaMatrix d_A = CudaMatrix(A, 2, 3);
    CudaMatrix d_B = CudaMatrix(B, 2, 3)

    dim3 threadsPerBlock(16, 16);
    dim3 numBlocks(N / threadsPerBlock.x, N / threadsPerBlock.y);

    // Perform matrix addition
    CudaMatrix d_C = d_A.matAdd(&d_B);

    // Print out resultant matrix

}