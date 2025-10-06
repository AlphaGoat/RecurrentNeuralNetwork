#ifndef LINEAR_ALGEBRA_H
#define LINEAR_ALGEBRA_H

class Matrix {
    public:
        int num_rows;
        int num_cols;
        float **elements;

        Matrix(int n_rows, int n_cols);
        Matrix(int n_rows, int n_cols, float **elms);
        ~Matrix();
        float getElement(int i, int j);
        void assignElement(int i, int j, float el);
        Matrix transpose();
        Matrix matMul(Matrix B);
};

#endif