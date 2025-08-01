#!/bin/bash
set -e

# This script runs the MOABB benchmark using the exca-based python script.
# The python script itself handles the parallelization and caching.

echo "Running MOABB benchmark..."
python run_moabb.py
echo "Benchmark finished."
