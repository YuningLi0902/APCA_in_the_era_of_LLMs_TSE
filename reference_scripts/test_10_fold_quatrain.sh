# !/bin/bash

python RunBaseline.py \
	--baseline Quatrain \
	--save_target_root . \
	--working_mode test \
	--division_mode fold \
	--dataset Lin2022TOSEM \
	--test_dataset LLMPatch \
	--model_path ../../../downloads/models/models--bert-large-cased-wwm \
	--message_path Quatrain/patch_message_llmpatch.pkl \
	--test_dataset_path ../datasets/LLMPatch_all_patches.pkl \
	--save_detailed_result \
	>> record_test_fold_quatrain.txt 2>&1
