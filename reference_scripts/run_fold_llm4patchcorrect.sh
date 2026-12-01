# !/bin/bash

python RunBaseline.py \
	--baseline LLM4PatchCorrect \
	--save_target_root . \
	--model_path ../../../downloads/models/models--bigcode--starcoderbase-7b \
	--offline_similar_sample_path LLM4PatchCorrect/offline_similar_patches_internal_allow_same_defect.json \
	>> record_run_fold_llm4patchcorrect.txt 2>&1
