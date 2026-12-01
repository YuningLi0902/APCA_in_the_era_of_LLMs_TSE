# !/bin/bash

python RunBaseline.py \
	--baseline RLSA \
	--save_target_root . \
	--division_mode fold \
	--ast_path RLSA/Preprocessing/ast_path_merge/java \
	--model_path ../../../downloads/models/models--bert-base-uncased \
	>> record_run_fold_rlsa_full_vocab.txt 2>&1
