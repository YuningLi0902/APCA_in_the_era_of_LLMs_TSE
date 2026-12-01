# !/bin/bash

python RunBaseline.py \
	--baseline Qamhaen \
	--save_target_root . \
	--model_path ../../../downloads/models/models--bert-large-cased-wwm \
	--division_mode fold \
	>> record_run_fold_qamhaen.txt 2>&1
