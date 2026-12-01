# !/bin/bash

python RunBaseline.py \
	--baseline LLM4PatchCorrect \
	--save_target_root . \
	--dataset LLMPatch \
	--model_path ../../../downloads/models/models--bigcode--starcoderbase-7b \
	--offline_similar_sample_path LLM4PatchCorrect/offline_similar_patches_llmpatch_allow_same_defect.json \
	>> record_test_fold_llm4patchcorrect.txt 2>&1
