# !/bin/bash

python RunBaseline.py \
	--baseline APPT \
	--save_target_root . \
	--working_mode test \
	--division_mode fold \
	--dataset LLMPatch \
	--test_dataset_path ../datasets/LLMPatch_all_patches.pkl \
	--model_path ../../../downloads/models/models--bert-base-uncased \
	>> record_test_fold_appt.txt 2>&1
