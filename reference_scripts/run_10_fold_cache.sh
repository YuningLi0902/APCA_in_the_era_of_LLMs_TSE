# !/bin/bash

python RunBaseline.py \
	--baseline CACHE \
	--save_target_root . \
	--division_mode fold \
	>> record_run_fold_cache_full_vocab.txt 2>&1
