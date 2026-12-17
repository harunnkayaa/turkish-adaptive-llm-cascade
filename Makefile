PY ?= .venv/bin/python
LOCAL ?= mlx-community/Qwen3.5-2B-4bit
CLOUD ?= standin:mlx-community/Qwen3.5-9B-4bit

.PHONY: setup data local cloud evaluate all serve test

setup:            ## create the virtualenv with MLX + dev extras (Apple Silicon)
	python3.11 -m venv .venv && .venv/bin/pip install -e ".[mlx,anthropic,dev]"

data:             ## download TTC4900 and write fit/calib/test splits
	$(PY) -c "from huggingface_hub import hf_hub_download as d; d('savasy/ttc4900','ttc4900/train-00000-of-00001.parquet',repo_type='dataset',local_dir='data/raw')"
	$(PY) -m cascade prepare

local:            ## local model on every split, both option orders (cached, resumable)
	$(PY) -m cascade local --model $(LOCAL)

cloud:            ## cloud tier on calib/test and the privacy variants (cached, resumable)
	$(PY) -m cascade cloud --cloud $(CLOUD)

evaluate:         ## fit estimators, choose thresholds on calib, report on test
	$(PY) -m cascade evaluate --model $(LOCAL) --cloud $(CLOUD)

all: data local cloud evaluate

serve:            ## HTTP router on :8000 (needs results/router.pkl)
	$(PY) -m cascade serve

test:
	$(PY) -m pytest -q
