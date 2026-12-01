# !/bin/bash

python RunBaseline.py \
	--baseline ODS \
	--save_target_root . \
	--working_mode test \
	--division_mode fold \
	--dataset Lin2022TOSEM \
	--test_dataset_path ../datasets/LLMPatch_all_patches.pkl \
	>> record_test_fold_ods.txt 2>&1
