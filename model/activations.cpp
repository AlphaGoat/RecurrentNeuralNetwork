/* Module for activation functions 
   Author: Peter Thomas
   Date: 5 October 2025
*/
#include <math.h>
#include "LinearAlgebra.hpp"


Vector softmax(Vector *in) {
    Vector out = Vector(in->num_elements);
    float elemSum = 0.0;
    for (int j = 0; j < in->num_elements; j++){
        elemSum += exp(in.getElement(j));
    }

    for (int i = 0; i < in->num_elements; i++) {
        out.assignElement(i, exp(in.getElement(i)) / elemSum)
    }
    return out;
}

Matrix matrixSoftmax(Matrix *in) {
    Matrix out = Matrix(in->num_rows, in->num_cols);
    for (int i = 0; i < in->num_rows; i++) {
        float denom = 0.0;
        for (int j = 0; j < in->num_cols; j++) {
            denom += exp(in->getElement(i, j))
        }

        for (int j = 0; j < in->num_cols; j++) {
            out.assignElement(i, j, exp(in->getElement(i, j) / denom));
        }
    }

    return out;
}