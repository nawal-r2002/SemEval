#!/bin/bash
#SBATCH --job-name=hyde-llama
#SBATCH --gres=gpu:H100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err


cd "${SLURM_SUBMIT_DIR}"
module load anaconda3
conda activate "${HOME}/scratch/envs/vllm"
set -euo pipefail
SPLIT="${1:-dev}"
MODEL="meta-llama/Llama-3.1-8B-Instruct"

export HF_HOME="${HOME}/scratch/hf_cache"   
export HF_HUB_OFFLINE=1                     
PORT=$((20000 + SLURM_JOB_ID % 10000))     

nvidia-smi --query-gpu=name,memory.total --format=csv
vllm serve "${MODEL}" --port "${PORT}" --max-model-len 16384 --seed 7650 \
    > "slurm/logs/vllm-${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID=$!
trap 'kill ${SERVER_PID} 2>/dev/null || true' EXIT

for _ in $(seq 1 120); do          # loading takes a few minutes; wait up to 10
    curl -sf "http://127.0.0.1:${PORT}/v1/models" > /dev/null && break
    kill -0 "${SERVER_PID}" 2>/dev/null || { echo "vLLM exited; see slurm/logs/vllm-${SLURM_JOB_ID}.log"; exit 1; }
    sleep 5
done
curl -sf "http://127.0.0.1:${PORT}/v1/models" || { echo "vLLM did not start"; exit 1; }

cd starter_kit/hyde
python generate_hyde_llama.py --split "${SPLIT}" \
    --base-url "http://127.0.0.1:${PORT}/v1" --model "${MODEL}" --reasoning-effort none \
    --max-output-tokens 300 --rpm 6000 --workers 16 \
    --out ../../data/generated_queries/hyde_llama_v1
