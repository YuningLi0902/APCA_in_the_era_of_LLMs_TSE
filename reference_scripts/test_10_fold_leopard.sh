# !/bin/bash

python RunBaseline.py \
	--baseline LEOPARD \
	--save_target_root . \
	--working_mode test \
	--division_mode fold \
	--dataset LLMPatch \
	--test_dataset_path ../datasets/LLMPatch_all_patches.pkl \
	--model_path ../../../downloads/models/models--bert-large-cased-wwm \
	>> record_test_fold_leopard.txt 2>&1
