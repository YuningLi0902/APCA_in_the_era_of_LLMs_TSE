# !/bin/bash

python RunBaseline.py \
	--baseline Peft \
	--save_target_root . \
	--division_mode fold \
	--ast_path RLSA/Preprocessing/ast_path/java \
	--bloom_path /home/liyuning/downloads/models/models--bigscience--bloom-1b \
	--model_path ../../../downloads/models/models--bert-base-uncased \
	>> record_run_fold_peft.txt 2>&1
