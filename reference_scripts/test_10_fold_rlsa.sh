# !/bin/bash

python RunBaseline.py \
	--baseline RLSA \
	--save_target_root . \
	--working_mode test \
	--division_mode fold \
	--dataset Lin2022TOSEM \
	--test_dataset_path ../datasets/LLMPatch_all_patches.pkl \
	--model_path ../../../downloads/models/models--bert-base-uncased \
	--ast_path RLSA/Preprocessing/ast_path_merge/java \
	>> record_test_fold_rlsa.txt 2>&1
