# !/bin/bash

python RunBaseline.py \
	--baseline PANTHER \
	--save_target_root . \
	--model_path ../../../downloads/models/models--bert-large-cased-wwm \
	--division_mode fold \
	>> record_run_fold_panther.txt 2>&1
