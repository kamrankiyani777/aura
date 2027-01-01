Confidence-Gated Decoding for Generative Aspect Sentiment Quad Prediction

Code for the paper Confidence-Gated Decoding for Efficient Generative Aspect Sentiment Quad Prediction (Kamran Aziz and Yaoxiang Yu, under revision).

The task is to extract every (aspect, category, opinion, sentiment) quadruple from a review. The method, AURA-Gate, extends the Dynamic Order Template (DOT) approach in two ways:

Confidence gate. Each generated quadruple gets a confidence score. Quadruples below a threshold, tuned on development data, are discarded.
Anchored training. The generator also sees one single-quadruple example per gold quadruple.

It needs two decoding passes per input, the same as DOT. The repository also contains AURA-Full, a larger pipeline with count hypotheses, support scores and re-decoding. It reaches the same F1 at a higher cost and is reported as a negative result.

Results

Exact-match scores averaged over nine datasets and five seeds.

System	P	R	F1	Passes
DOT (our re-implementation, no test labels at inference)	49.50	50.04	49.76	2
DOT + gate	57.10	46.48	50.85	2
AURA-Gate	56.04	47.50	51.18	2
AURA-Full	56.32	47.30	51.18	2.54
MvP, 3 views	51.05	51.53	51.28	3
MvP, 15 views	51.68	51.55	51.60	15

AURA-Gate improves on DOT by 1.42 points (95% hierarchical bootstrap interval 0.51 to 2.11). Its advantage over DOT + gate (0.33 points) is not statistically clear. It raises precision and lowers recall. Scores for each run are in results/aura_gate_scores.csv.

Installation

Tested with Python 3.10.12, PyTorch 2.11.0 (CUDA 12.8) and Transformers 5.19.0 on one 16 GB GPU.

bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements_aura.txt

MvP, Paraphrase and DLO need Transformers 4.14.1 and a separate environment. See docs/baselines.md.

Data

This repository contains code only: no datasets, trained models or cached outputs. The experiments use the splits released with DOT: R15 and R16 (ASQP), Lap and Rest (ACOS), and M-Rest, M-Lap, Books, Clothing and Hotel (MEMD). See docs/data.md for sources and folder layout. Please cite the original datasets.

Usage

Check the installation on a small subset:

bash
SMOKE=1 DATASETS="R15" SEEDS="5" bash run_aura.sh

Train the models and cache their outputs:

bash
DATASETS="R15" SEEDS="5 10 15 20 25" bash run_aura.sh   # one dataset
bash run_aura.sh                                        # all nine datasets

Run AURA-Gate on the cached outputs (CPU only) and compare with the published scores:

bash
python scripts_aura/aura_gate.py --dataset R15 --check results/aura_gate_scores.csv

Apply the gate to DOT's own generator:

bash
for s in 5 10 15 20 25; do
  python scripts_aura/infer.py --dataset R15 --seed $s --split dev --gen g_dot --no_reviews
done
python scripts_aura/gate_on_dot.py --dataset R15 --seeds 5 10 15 20 25

--check expects the caches behind the paper. Newly trained models can give slightly different scores, because GPU training is not fully deterministic.

Structure
Path	Contents
aura/	Decision logic, calibration, metrics, data and views
scripts_aura/aura_gate.py	AURA-Gate
scripts_aura/gate_on_dot.py	DOT + gate
scripts_aura/train.py, infer.py, tune.py, evaluate.py	Training, cached decoding, and tuning and evaluation of AURA-Full
analysis/	Ablations, bootstrap and threshold analyses
baselines/	Scripts for MvP, the step-matched control, Paraphrase and DLO
results/	Two small tables: AURA-Gate scores and selected settings for each run
tests_aura/	Tests that need no GPU
Note on names

In the code and some result files, aura or full means AURA-Full, A means AURA-Gate, g is the anchored generator and g_dot is DOT's generator.

Acknowledgements

This work builds on DOT (Jun and Lee, 2025) and MvP (Gou et al., 2023).

Licence

MIT, see LICENSE. Third-party code keeps its own licence.

Citation

See CITATION.cff. Publication details will be added when available.
