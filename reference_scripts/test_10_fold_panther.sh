# !/bin/bash

python RunBaseline.py \
	--baseline PANTHER \
	--save_target_root . \
	--working_mode test \
	--division_mode fold \
	--dataset LLMPatch \
	--model_path ../../../downloads/models/models--bert-large-cased-wwm \
	--test_dataset_path ../datasets/LLMPatch_all_patches.pkl \
	>> record_test_fold_panther.txt 2>&1
