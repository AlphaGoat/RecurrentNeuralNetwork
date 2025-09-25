#include <cuda_runtime.h>
#include <curand.h>

struct HeUniformInitialization {

};

__global__ void HeUniformInitialiation(float **weightMatrix, int num_rows, int num_cols) {
    /* Num rows is going to be equal to number of output nodes, num cols 
       equal to the number of input nodes
    */
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
}