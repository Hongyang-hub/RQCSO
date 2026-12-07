#!/bin/sh
# Build the official CEC2017 and CEC2022 test functions as shared libraries (Linux, gcc/g++).
set -e
cd "$(dirname "$0")"
gcc -O2 -fPIC -shared -o CEC2017/cec17_test_func.so CEC2017/cec17_test_func.c -lm
g++ -O2 -fPIC -shared -o CEC2022/cec22_test_func.so CEC2022/cec22_test_func_linux.cpp -lm
echo "built CEC2017/cec17_test_func.so and CEC2022/cec22_test_func.so"
