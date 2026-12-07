#!/bin/bash
#SBATCH --account=your-account
#SBATCH --partition=short
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=48
#SBATCH --mem=120G
#SBATCH --job-name=cpu-py
#SBATCH --output=/path/to/work/arcagi/logs/cpu_py_%j.log
# Generic CPU python job on Eden: sbatch cpu_py.sbatch <script.py> [args...]
# No --export: Eden holds any job submitted with an explicit --export
# (user_env_retrieval_failed_requeued_held); positional args work.
A=/path/to/work/arcagi
V=/path/to/work/venvs/venv-diff
cd $A
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
echo "running: $@ on $(hostname)"
$V/bin/python "$@"
