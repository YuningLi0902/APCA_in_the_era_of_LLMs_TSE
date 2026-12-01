# !/bin/bash

python RunBaseline.py \
	--baseline ODS \
	--save_target_root . \
	--division_mode fold \
	>> record_run_fold_ods_full_vocab.txt 2>&1
