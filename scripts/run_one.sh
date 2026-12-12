#!/usr/bin/env bash
# Runs a single training job. Called by run_experiments.sh with the train.py
# arguments, the log goes to logs/<run-name>.log
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
name=$(echo "$@" | sed -E 's/.*--run-name ([^ ]+).*/\1/')
echo "starting $name"
"$PYTHON" train.py "$@" > "logs/$name.log" 2>&1
echo "finished $name"
