// Parameters related to GPU-device (thread count, number of blocks, etc.) kept here

#define N 1024

dim3 threadsPerBlock(16, 16);
dim3 numBlocks(N / threadsPerBlock.x, N / threadsPerBlock.y);