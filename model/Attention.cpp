// Implements transformer encoder / decoder architecture
#include <cmath>
#include "activations.hpp"
#include "LinearAlgebra.hpp"


class AttentionLayer {
    public: 
        int dim_k;
        int dim_v;
        Matrix W_q;
        Matrix W_k;
        Matrix W_v;

        AttentionLayer(int d_k, int d_v, Initializer *kernelInit) : dim_k(d_k), dim_v(d_v) {

            // Initialize Query, key, and value matrices
            W_q = Matrix(d_k, d_k, kernelInit);
            W_k = Matrix(d_k, d_k, kernelInit);
            W_v = Matrix(d_k, d_v, kernelInit)
        };

        ~AttentionLayer() {
            // Free memory for all weight matrices
            for (int i = 0; i < dim_k; i++) {
                free(W_q[i]);
                free(W_k[i]);
                free(W_v[i]);
            }
        };

        Matrix forward(Matrix *input) {
            // Forward pass of layer
            Matrix x = W_q.matMul(W_k.transpose()).scalarMult(1. / sqrt(dim_k));
            x = matrixSoftmax(&x);

            Matrix out = x.matMul(W_q);
            return out;
        }
};


class MultiHeadAttentionLayer {
    public: 
        MultiHeadAttentionLayer() {};
        ~MultiHeadAttentionLayer() {};
};


class SinusoidalPositionalEncoding {
    public:
        int dim;

    SinusoidalPositionalEncoding(int d) : dim(d) {};
    ~SinusoidalPositionalEncoding() {};

    Matrix forward(Matrix *input) {
        // Forward pass of layer
        Matrix out = Matrix(input->num_rows, dim);

        for (int i = 0; i < input->num_rows; i++) {
            for (int j = 0; j < dim; j++) {
                float element;
                if (j % 2 == 0) {
                    element = sin((float) i / pow(1e4, (2 * j) / dim));
                }
                else {
                    element = cos((float) i / pow(1e4, (2 * (j - 1)) / dim));
                }
                out.assignElement(i, j, element) ;
            }
        }

        return out;
    }
};