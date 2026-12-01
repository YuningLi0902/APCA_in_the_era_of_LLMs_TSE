# !/bin/bash

python RunBaseline.py \
	--baseline Peft \
	--save_target_root . \
	--working_mode test \
	--division_mode fold \
	--dataset Lin2022TOSEM \
	--test_dataset_path ../datasets/LLMPatch_all_patches.pkl \
	--model_path ../../../downloads/models/models--bert-base-uncased \
	--bloom_path /home/liyuning/downloads/models/models--bigscience--bloom-1b \
	--ast_path RLSA/Preprocessing/ast_path_merge/java \
	--save_detailed_result \
	>> record_test_fold_peft.txt 2>&1
