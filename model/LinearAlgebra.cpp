#include <string>
#include <stdexcept>


class Matrix {

    public:
        int num_rows;
        int num_cols;
        float **elements;

        Matrix(int n_rows, int n_cols) : num_rows(n_rows), num_cols(n_cols) {
            // Allocate memory for matrix elements
            for (int i = 0; i < n_rows; i++) {
                elements[i] = (float *) malloc(n_cols * sizeof(float));
            }
        };

        Matrix(int n_rows, int n_cols, Initializer *kernelInit) : num_rows(n_rows), num_cols(n_cols) {
            // Allocate memory for matrix elements
            for (int i = 0; i < n_rows; i++) {
                elements[i] = (float *) malloc(n_cols * sizeof(float));

                // Initialize individual elements in matrix
                for (int j = 0; j < n_cols; j++) {
                    elements[i][j] = kernelInit->sample();
                }
            }
        };

        Matrix(int n_rows, int n_cols, float **elm) : num_rows(n_rows), num_cols(n_cols) {
            // Allocate memory for matrix elements
            for (int i = 0; i < n_rows; i++) {
                elements[i] = (float *) malloc(n_cols * sizeof(float));
            }

            // Fill elements in matrix
            for (int i = 0; i < n_rows; i++) {
                for (int j = 0; j < n_cols; j++) {
                    elements[i][j] = elm[i][j];
                }
            }
        }

        ~Matrix() {
            // Free pointers
            for (int i = 0; i < num_rows; i++) {
                free(elements[i]);
            }
        }

        float getElement(int i, int j) {
            return elements[i][j];
        }

        void assignElement(int i, int j, float el) {
            elements[i][j] = el;
        }

        Matrix transpose() {
            // Get matrix transpose
            Matrix t = Matrix(num_cols, num_rows);

            for (int i = 0; i < num_rows; i++) {
                for (int j = 0; j < num_cols; j++) {
                    t.assignElement(j, i, elements[i][j]);
                }
            }

            return t;
        }

        Matrix matMul(Matrix *B) {
            // Perform matrix multiplication

            // Check that matrix dimensions allow multiplication operation
            if (num_cols != B->num_rows) {
                std::string err_msg = "Dimension error: matrix A (" + std::to_string(num_rows) + "," + std::to_string(num_cols) + ")";
                err_msg += " cannot be multiplied by matrix B (" + std::to_string(B->num_rows) + "," + std::to_string(B->num_cols) + ")\n" ;
                throw std::runtime_error(err_msg);
            }

            // Initialize output matrix
            Matrix out(num_rows, B->num_cols);

            for (int i = 0; i < num_rows; i++) {
                for (int j = 0; j < B->num_cols; j++) {
                    float elem = 0.0;
                    for (int m = 0; m < num_cols; m++) {
                        elem += this->getElement(i, m) * B->getElement(m, j);
                    }
                    out.assignElement(i, j, elem);
                }
            }

            return out;
        }

        Matrix scalarMult(float scalar) {
            // Scalar multiplication across matrix
            for (int i = 0; i < num_rows; i++) {
                for (int j = 0; j < num_cols; j++) {
                    elements[i][j] *= scalar;
                }
            }
        }
};


class Vector {
    public:
        int num_elements;
        float *elements;

        Vector(int n_elements) : num_elements(n_elements) {
            elements = (float *) malloc(num_elements * sizeof(float));
        }

        Vector(int n_elements, float *elems) : num_elements(n_elements) {
            elements = (float *) malloc(num_elements * sizeof(float));
            for (int i = 0; i < n_elements; i++) {
                elements[i] = elems[i];
            }
        }

        ~Vector() { free(elements); }

        void assignElement(int i, float elem) {
            elements[i] = elem;
        }

        float getElement(int i) {
            return elements[i];
        }
};