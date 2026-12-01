# !/bin/bash

python RunBaseline.py \
	--baseline CACHE \
	--save_target_root . \
	--working_mode test \
	--division_mode fold \
	--dataset Lin2022TOSEM \
	--test_dataset_path ../datasets/LLMPatch_all_patches.pkl \
	--ast_path CACHE/Preprocessing/ast_path_merge/java \
	>> record_test_fold_cache.txt 2>&1
