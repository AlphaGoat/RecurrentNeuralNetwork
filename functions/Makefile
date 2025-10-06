CC = g++
CFLAGS = -g 

all: test_kernels

test_kernels: kernels.o
	$(CC) -o test_kernels -L/ -lcuda -lcudart test_kernels.cpp kernels.o

kernels.o:
	nvcc -c -arch=sm_20 kernels.cu

clean: rm -f *.o test_kernels