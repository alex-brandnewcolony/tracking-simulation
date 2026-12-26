#!/bin/bash
library_path=/usr/local/cuda/lib
output_filename=tracking

rm ${output_filename}

g++ --compile main.cpp
nvcc --compile cuda.cu
g++ -Wall -L${library_path} -lcudart *.o -o ${output_filename}
rm *.o
