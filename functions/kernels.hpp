class CudaMatrix {
    public:
        float **elements;
        int num_rows;
        int num_cols;

        CudaMatrix(float **cpuMatrix, int n_rows, int n_cols);
        ~CudaMatrix();
        CudaMatrix matAdd(CudaMatrix *d_B);
        CudaMatrix matMul(CudaMatrix *d_B);
};