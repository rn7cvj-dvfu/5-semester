# Create tests directory if it doesn't exist
mkdir -p tests

# Run generator 20 times
for i in {1..20}
do
    echo "Generating test $i"
    python3 gen.py > tests/$i.in
done