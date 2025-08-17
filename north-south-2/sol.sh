#!/bin/bash

# Create tests directory if not exists
mkdir -p tests

# Run solution for each test case
for i in {1..20}
do
    echo "Processing test $i"
    python3 sol.py < tests/$i.in > tests/$i.out
done