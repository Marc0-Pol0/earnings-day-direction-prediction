#!/bin/bash
# Train/evaluate one configuration on the ETH student cluster.
# Submit from the repository root, e.g.:
#   sbatch scripts/train_slurm.sh --model attention --no-sentiment

#SBATCH --job-name=ea-train
#SBATCH --account=deep_learning
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

source /etc/profile.d/modules.sh
module load cuda/12.8

cd "${SLURM_SUBMIT_DIR:-.}"
source venv/bin/activate

echo "Starting training..."
python src/models/train.py "$@"

deactivate
