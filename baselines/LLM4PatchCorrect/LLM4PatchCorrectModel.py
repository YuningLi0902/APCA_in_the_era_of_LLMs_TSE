import os
import re
import sys
from pathlib import Path

import torch
from torch.utils.data import TensorDataset, RandomSampler, SequentialSampler, DataLoader
from tqdm import *

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from transformers.deepspeed import HfDeepSpeedConfig

import numpy as np

ROOT_DIR = Path(__file__).parent.parent.parent
sys.path.append(str(ROOT_DIR))
from util.EvalHelper import evl
from util.FileHelper import LoadPickleFile, LoadJson, ReadFileContent
from util.PatchHelper import LoadPatches, ExtractPatchInfo, FormatPatchContent


def GetDataloader(inputs, batch_size, is_training):
    shape = inputs["input_ids"].shape
    for v in inputs.values():
        if v.shape != shape:
            print(v.shape, shape)
        assert v.shape == shape

    if "labels" in inputs:
        dataset = TensorDataset(inputs["input_ids"],
                                inputs["attention_mask"],
                                inputs["token_type_ids"],
                                inputs["labels"])

    else:
        dataset = TensorDataset(inputs["input_ids"],
                                inputs["attention_mask"],
                                inputs["token_type_ids"])

    if is_training:
        sampler = RandomSampler(dataset)
    else:
        sampler = SequentialSampler(dataset)

    dataloader = DataLoader(dataset, sampler=sampler, batch_size=batch_size)
    return dataloader


def BuildPrompt(content_of_patch, similar_patches=None, test_info=None, coverage_info=None, maximum_trace=29):
    prompt_elements = []
    if test_info:
        description_prompt = "\nThe bug refers to " + " and ".join([item[1] for item in test_info])
    else:
        description_prompt = "The bug info is not available now"
    prompt_elements.append(description_prompt + '\n')
    if test_info:
        trace_prompt = "The execution traces of the bug are: " + '\n'.join(
            '\n'.join([item[2] for item in test_info]).strip().split('\n')[:maximum_trace])
        failing_test_prompt = "Originally the buggy code cannot pass some failing test cases and now the patched code can pass them. Those failing test cases are:\n" + '\n'.join(
            [item[0] for item in test_info])
    else:
        trace_prompt = "The execution trace info is not available now"
        failing_test_prompt = "The failing test case info is not available now"
    prompt_elements.append(trace_prompt)
    prompt_elements.append(failing_test_prompt + '\n')
    if coverage_info:
        coverage_prompt = "Although this patch can pass available test cases, the available test cases only cover limited coverages:\n" + coverage_info
    else:
        coverage_prompt = "The coverage info is not available now"
    prompt_elements.append(coverage_prompt + '\n')
    prompt_elements.append('\n')
    if similar_patches:
        similar_prompt_1 = "For your reference, there are labeled examples similar to the input patch: "
        similar_prompt_text = similar_prompt_1
        for sample in similar_patches:
            similar_prompt_2 = "Q: It was wrong or correct? A: It was {}".format(
                "correct" if sample[1] == 1 else "wrong")
            similar_prompt_text += re.sub(r"\s+", ' ', sample[0].strip()) + ' ' + similar_prompt_2 + ' '
        prompt_elements.append(similar_prompt_text)

    assert content_of_patch.strip() != ""
    prompt_elements[-1] += ' ' + re.sub(r"\s+", ' ', content_of_patch).strip()
    complete_prompt = '\n'.join(prompt_elements)
    return complete_prompt


class LLM4PatchCorrectModel(object):
    def __init__(self, model_path="default", retrieval_model_path="default", enhance_info_path="default",
                 offline_similar_sample_path="default", dataset_name="Lin2022TOSEM"):
        import deepspeed
        if os.path.exists(model_path):
            self.model_path = model_path
        else:
            self.model_path = "../../../../downloads/models/models--bigcode--starcoderbase-7b"
        if os.path.exists(retrieval_model_path):
            self.retrieval_model_path = retrieval_model_path
        else:
            self.retrieval_model_path = "retrieval/pretrained_retrieval_model_cls_dropout_0.15/best"
        if os.path.isfile(enhance_info_path):
            self.enhance_info_path = enhance_info_path
        else:
            self.enhance_info_path = "llm4patchcorrect_d4j12_enhance_info.pkl"
        if os.path.isfile(offline_similar_sample_path):
            self.offline_similar_sample_path = offline_similar_sample_path
        else:
            self.offline_similar_sample_path = "offline_similar_patches_internal.json"

        self.dataset_name = dataset_name

        torch.cuda.empty_cache()
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        local_rank = int(os.getenv("LOCAL_RANK", "0"))
        world_size = int(os.getenv("WORLD_SIZE", "1"))
        torch.cuda.set_device(local_rank)
        deepspeed.init_distributed()

        config = AutoConfig.from_pretrained(self.model_path, )
        try:
            model_hidden_size = config.d_model
        except:
            model_hidden_size = config.max_position_embeddings
        train_batch_size = 1 * world_size

        ds_config = {
            "fp16": {
                "enabled": True
            },
            "bf16": {
                "enabled": False
            },
            "zero_optimization": {
                "stage": 3,
                "offload_param": {
                    "device": "none",
                    "pin_memory": True
                },
                "overlap_comm": True,
                "contiguous_gradients": True,
                "reduce_bucket_size": model_hidden_size * model_hidden_size,
                "stage3_prefetch_bucket_size": 0.9 * model_hidden_size * model_hidden_size,
                "stage3_param_persistence_threshold": 10 * model_hidden_size
            },
            "steps_per_print": 20000,
            "train_batch_size": train_batch_size,
            "train_micro_batch_size_per_gpu": 1,
            "wall_clock_breakdown": False,
            "comms_logger": {
                "enabled": False,
                "verbose": False,
                "prof_all": False,
                "debug": False,
                "prof_ops": ["all_reduce"]
            }
        }
        dschf = HfDeepSpeedConfig(ds_config)
        model = AutoModelForCausalLM.from_pretrained(self.model_path, )

        ds_engine = deepspeed.initialize(model=model, config_params=ds_config)[0]
        self.model = ds_engine.module

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.eval()

        self.max_length = 4000

        # Align tokenizer/model special tokens and embedding size
        try:
            if self.tokenizer.pad_token_id is None:
                # Prefer EOS as PAD if available; fall back to BOS
                if getattr(self.tokenizer, 'eos_token_id', None) is not None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                elif getattr(self.tokenizer, 'bos_token_id', None) is not None:
                    self.tokenizer.pad_token = self.tokenizer.bos_token
            if getattr(self.model.config, 'pad_token_id', None) is None and self.tokenizer.pad_token_id is not None:
                self.model.config.pad_token_id = self.tokenizer.pad_token_id
            # Ensure vocab size alignment between tokenizer and model
            if getattr(self.model.config, 'vocab_size', None) != len(self.tokenizer):
                self.model.resize_token_embeddings(len(self.tokenizer))
        except Exception:
            pass

        self.patches = None
        self.enhance_info = None
        self.similar_samples = None
        self.prompts = None
        self.correctness = None
        self.predictions = None

        self.templates = [
            "Q: It was wrong or correct? A: It was correct",
            "Q: It was wrong or correct? A: It was wrong"
        ]

    def GetInputDevice(self):
        try:
            return self.model.get_input_embeddings().weight.device
        except Exception:
            return self.device

    def Forward(self, input_ids, attention_mask, token_type_ids, labels=None, return_logits=False):
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits[..., :-1, :].contiguous()

        if return_logits:
            softmax = torch.nn.Softmax(dim=-1)
            return -torch.log(softmax(logits))

        if labels is None:
            labels = input_ids
        labels = labels[..., 1:].contiguous()
        label_mask = token_type_ids[..., 1:].contiguous()

        loss_fct = torch.nn.CrossEntropyLoss(reduction="none")

        losses = loss_fct(logits.view(-1, logits.size(-1)),
                          labels.view(-1))  # [batch_size, length]
        losses = losses.view(logits.size(0), logits.size(1)) * label_mask
        return torch.sum(losses, axis=1) / torch.sum(label_mask, axis=1)

    def Inference(self, inputs, batch_size, return_logits=False):
        dataloader = GetDataloader(inputs, batch_size, is_training=False)

        all_losses = []
        for batch in dataloader:
            input_device = self.GetInputDevice()
            input_ids = batch[0].to(input_device)
            attention_mask = batch[1].to(input_device)
            token_type_ids = batch[2].to(input_device)

            if len(batch) == 3:
                labels = None
            else:
                labels = batch[3].to(input_device)

            with torch.no_grad():
                loss = self.Forward(input_ids, attention_mask, token_type_ids,
                                    labels=labels, return_logits=return_logits)

            all_losses += loss.cpu().detach().numpy().tolist()

        return all_losses

    def PrepareData(self):
        self.patches = LoadPatches(self.dataset_name, prefix="../datasets/", no_diff_head=True)
        self.enhance_info = LoadPickleFile(self.enhance_info_path)
        self.similar_samples = LoadJson(self.offline_similar_sample_path, encoding="utf-8")

        self.prompts = []
        self.correctness = []
        for patch in tqdm(self.patches):
            correctness, proj, bug_id, tool = ExtractPatchInfo(patch[0], self.dataset_name)
            # if tool == "dev":
            #     continue
            self.correctness.append(correctness)
            enhance_info_key = "{}-{}".format(proj, bug_id)
            enhance_info = self.enhance_info.get(enhance_info_key)

            similar_patches = []
            path_parts = patch[0].replace('\\', '/').split('/')
            try:
                dataset_index = path_parts.index(self.dataset_name)
                relative_patch_path = '/'.join(path_parts[dataset_index:])
            except ValueError:
                relative_patch_path = Path(patch[0]).name
            similar_patch_list = self.similar_samples.get(relative_patch_path, [])
            for similar_path, similar_correctness, similarity_score in similar_patch_list:
                try:
                    full_path = os.path.join("../datasets", similar_path)
                    if not os.path.exists(full_path):
                        similar_content = ""
                    else:
                        patch_content = ReadFileContent(full_path)
                        similar_content = FormatPatchContent(patch_content, no_diff_head=True)
                except Exception as e:
                    print(f"Warning: Failed to load patch content from {similar_path}: {e}")
                    similar_content = ""
                if similar_content.strip():
                    similar_patches.append((similar_content, similar_correctness))

                    print(f"Loaded {len(similar_patches)} similar patches for {relative_patch_path}")
                else:
                    print(f"No similar patches found for {relative_patch_path}")

            prompt = BuildPrompt(patch[1], similar_patches, enhance_info[0], enhance_info[1])
            self.prompts.append(prompt)

    def BuildInputsWithLabelMask(self, prompts):
        # Build inputs like original pipeline: prompt body + fixed template + label tokens,
        # mask loss only on label tokens. Always preserve the final template by truncating body first.
        max_len = self.max_length
        bos_id = getattr(self.tokenizer, 'bos_token_id', None)
        eos_id = getattr(self.tokenizer, 'eos_token_id', None)
        pad_id = getattr(self.tokenizer, 'pad_token_id', None)
        if pad_id is None:
            pad_id = eos_id if eos_id is not None else 0

        prefixes = [self.tokenizer(template)["input_ids"] for template in self.templates]
        idx = [idx for idx, _prefixes in enumerate(zip(*prefixes))
               if not np.all([_prefixes[0] == _prefix for _prefix in _prefixes])][0]

        test_inputs = []

        for prompt in prompts:
            # Split body and template by suffix match to ensure we keep the template
            body_text = prompt

            body_tokens = self.tokenizer(body_text)["input_ids"]

            truncated = np.sum([len(body_tokens) > self.max_length - 16])
            if truncated > 0:
                body_tokens = body_tokens[:self.max_length - 16]

            test_inputs.append(body_tokens)

        input_ids, attention_mask, token_type_ids = [], [], []
        for i in range(len(prefixes)):
            prefix = prefixes[i].copy()
            complete_prompt_tokens = [test_input + prefix[:idx] for test_input in test_inputs]
            for train_input in complete_prompt_tokens:
                for test_input in [prefix[idx:]]:
                    train_input = [bos_id] + train_input
                    test_input = test_input + [eos_id]
                    if len(train_input) + len(test_input) > self.max_length:
                        train_input = train_input[len(train_input) + len(test_input) - self.max_length:]
                        assert len(train_input) + len(test_input) == self.max_length
                    n_mask = self.max_length - len(train_input) - len(test_input)
                    assert n_mask >= 0, (self.max_length, len(train_input), len(test_input))
                    _input_ids = train_input + test_input + [0 for _ in range(n_mask)]
                    _attention_mask = [1 for _ in train_input + test_input] + [0 for _ in range(n_mask)]
                    _token_type_ids = [0 for _ in train_input] + [1 for _ in test_input[:(len(test_input) - 1)]] + [
                        0] + [0 for _ in range(n_mask)]
                    input_ids.append(_input_ids)
                    attention_mask.append(_attention_mask)
                    token_type_ids.append(_token_type_ids)

        return {
            'input_ids': torch.LongTensor(input_ids),
            'attention_mask': torch.LongTensor(attention_mask),
            'token_type_ids': torch.LongTensor(token_type_ids)
        }

    def Evaluate(self):
        assert len(self.prompts) == len(self.correctness)
        print(len(self.correctness))
        # Process one sample at a time to minimize memory
        self.predictions = []

        for prompt in tqdm(self.prompts, desc="Evaluating"):
            inputs = self.BuildInputsWithLabelMask([prompt])

            losses = self.Inference(inputs, batch_size=1, return_logits=False)
            # Expect two losses: [loss_correct, loss_wrong]
            if len(losses) >= 2:
                # Remove priors (contextual calibration)
                loss_correct = losses[0]
                loss_wrong = losses[1]
                pred = 1 if loss_correct <= loss_wrong else 0  # follow the original llm4patchcorrect repo
            else:
                # Fallback if only one value returned for any reason
                pred = 1 if (len(losses) == 1 and losses[0] <= 0) else 0
            self.predictions.append(pred)
        return evl(self.correctness, self.predictions, return_raw=True), [patch[0] for patch in self.patches]

    def RunPredictPipeline(self):
        self.PrepareData()
        return self.Evaluate()
