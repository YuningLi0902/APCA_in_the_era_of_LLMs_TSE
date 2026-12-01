# !/bin/bash

python RunBaseline.py \
	--baseline APPT \
	--save_target_root . \
	--division_mode fold \
	--model_path ../../../downloads/models/models--bert-base-uncased \
	>> record_run_fold_appt.txt 2>&1
