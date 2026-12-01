import os
import re
import json
import subprocess
import sys

from pathlib import Path
from scipy.spatial import distance
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer
from typing import Dict, Any

import numpy as np
import xgboost as xgb

ROOT_DIR = Path(__file__).parent.parent.parent
sys.path.append(str(ROOT_DIR))
from util.EvalHelper import evl
from util.FileHelper import DumpPickleFile, LoadPickleFile, ReadFileContent, DumpJson, WriteFile
from util.OSHelper import SubprocessRun
from util.PatchHelper import ExtractPatchInfo
from baselines.RLSA.source.model.model import *
from baselines.RLSA.source.model.dataset_builder import DatasetBuilder
from baselines.RLSA.source.model.dataset_reader_binary import DatasetReader


INSTRUCTION_PROMPT = "Human: Please let Assistant output '''1''' or '''0''' according to the content of input."
INPUT_PROMPT = "input: {}"
ASSISTANT_PROMPT = "Assistant: {}"
HISTORY_PROMPT_1 = "Human: " + INSTRUCTION_PROMPT + "\n\n" + INPUT_PROMPT
HISTORY_PROMPT_2 = ASSISTANT_PROMPT

TRAIN_YAML_TEXT = """
### model
model_name_or_path: {model_name_or_path}
trust_remote_code: true

### method
stage: sft
do_train: true
finetuning_type: lora
lora_rank: 8
lora_target: query_key_value

### dataset
dataset_dir: /home/liyuning/experiments/APCAHOWFAR/baselines/Peft/data
dataset: tmp_train_prompts
template: default
cutoff_len: 2048
#max_samples: 1000
overwrite_cache: true
preprocessing_num_workers: 16
dataloader_num_workers: 4

### output
output_dir: {output_dir}
logging_steps: 10
save_steps: 1000
plot_loss: true
overwrite_output_dir: true
save_only_model: false
report_to: none  # choices: [none, wandb, tensorboard, swanlab, mlflow]

### train
per_device_train_batch_size: 2
gradient_accumulation_steps: 4
lora_dropout: 0.1
learning_rate: 5.0e-5
num_train_epochs: 5.0
lr_scheduler_type: cosine
warmup_ratio: 0.1
fp16: true
ddp_timeout: 180000000
resume_from_checkpoint: null

### eval
eval_dataset: tmp_valid_prompts
per_device_eval_batch_size: 4
eval_strategy: steps
eval_steps: 500
"""

TEST_YAML_TEXT = """
### model
model_name_or_path: {model_name_or_path}
adapter_name_or_path: {adapter_name_or_path}
trust_remote_code: true

### method
stage: sft
do_predict: true
finetuning_type: lora
lora_rank: 8
lora_target: query_key_value
# lora_dropout: 0.1

### dataset
dataset_dir: /home/liyuning/experiments/APCAHOWFAR/baselines/Peft/data
eval_dataset: {eval_dataset}
template: default
cutoff_len: 2048
overwrite_cache: true
preprocessing_num_workers: 16
# fp16: true

### output
output_dir: {output_dir}
overwrite_output_dir: true

### eval
per_device_eval_batch_size: 4
predict_with_generate: true

temperature: 0.01
"""


def ParseInfo(patch_file: str):
    info = os.path.basename(patch_file).replace('\\', '/').split('-')
    info[0] = "Defects4J"
    if info.__len__() == 4:
        info[3] = info[3].split('.')[0]
        tool, project, bug_id, apr = info
    else:
        tool, project, bug_id, apr, _ = info
    if patch_file.endswith(".txt"):
        patch_id = int(os.path.basename(patch_file).split('.')[0])
    else:
        patch_id = int(os.path.basename(patch_file).split('-')[0][5:])
    return apr, tool, project, bug_id, patch_id


def ConvertASTPatchName(source):
    if "correct" in source:
        path_prefix = "merge_patches_methods/correct"
    elif "overfitting" in source:
        path_prefix = "merge_patches_methods/overfitting"
    else:
        return None
    apr, tool, project, bug_id, patch_id = ParseInfo(source)
    method_out_path_prefix = path_prefix + '/methods' + '/' + tool + '/' + '_'.join(
        [tool, project, str(bug_id)]) + '/' + apr + '_' + str(patch_id)
    return method_out_path_prefix


def GetCrossFeatures(embeddings_1, embeddings_2):
    def subtraction(buggy, patched):
        return buggy - patched

    def multiplication(buggy, patched):
        return buggy * patched

    def cosine_similarity(buggy, patched):
        dot_product = np.dot(buggy, patched)
        norm_1 = np.linalg.norm(buggy)
        norm_2 = np.linalg.norm(patched)
        cosine = dot_product / (norm_1 * norm_2)
        return cosine

    def euclidean_similarity(buggy, patched):
        return distance.euclidean(buggy, patched)

    features = []
    for i in range(len(embeddings_1)):
        embedding1 = embeddings_1[i]
        embedding2 = embeddings_2[i]
        subtract = subtraction(embedding1, embedding2)
        multiple = multiplication(embedding1, embedding2)
        cosine = cosine_similarity(embedding1, embedding2)
        euclidean = euclidean_similarity(embedding1, embedding2)
        feature = np.hstack((subtract, multiple, cosine, euclidean))
        features.append(feature)
    return features


def BuildPrompt(patches, embeddings, dataset_name, k=5, beta=0.9, allow_same_bug=False,
                retrieval_patches=None, retrieval_embeddings=None):
    matrix = np.vstack(embeddings)
    if len(matrix) != len(patches):
        raise ValueError("Query patches and embeddings are not aligned")
    if retrieval_patches is None:
        retrieval_patches = patches
        sim_matrix = cosine_similarity(matrix)
    else:
        candidates = np.vstack(retrieval_embeddings)
        if len(candidates) != len(retrieval_patches):
            raise ValueError("Retrieval patches and embeddings are not aligned")
        sim_matrix = 1 - distance.cdist(matrix, candidates, metric="cosine")
    prompts = []
    for i in range(len(patches)):
        patch = patches[i]
        input_content = patch[1]
        correctness, proj, bug_id, tool = ExtractPatchInfo(patch[0], dataset_name)
        assistant_content = str(correctness)
        target_similarities = np.where(np.isfinite(sim_matrix[i]), sim_matrix[i], -np.inf)
        sim_results = [(j, sim) for j, sim in enumerate(target_similarities)]
        sim_results.sort(key=lambda x: x[1], reverse=True)
        history_samples = []
        for index, score in sim_results:
            if len(history_samples) >= k or score < beta:
                break
            his_patch = retrieval_patches[index]
            if patch[0] == his_patch[0]:
                continue
            his_label, his_proj, his_bug_id, his_tool = ExtractPatchInfo(his_patch[0], dataset_name)
            if not allow_same_bug and his_proj == proj and his_bug_id == bug_id:
                continue
            history_samples.append((his_patch[1], str(his_label)))
        history = []
        for his_input, his_assistant in history_samples:
            history_every = [HISTORY_PROMPT_1.format(his_input), HISTORY_PROMPT_2.format(his_assistant)]
            history.append(history_every)
        json_data = dict()
        json_data["instruction"] = INSTRUCTION_PROMPT
        json_data["input"] = INPUT_PROMPT.format(input_content)
        json_data["output"] = ASSISTANT_PROMPT.format(assistant_content)
        json_data["history"] = history
        prompts.append(json_data)
    return prompts


class PeftModel(object):
    def __init__(self, model_save_target, slice_text_path="default", dataset_path="default", model_path="default",
                 bloom_path="default", train_data_file="default", valid_data_file="default", test_data_file="default",
                 dataset_name="Lin2022TOSEM", working_mode="train", retrieval_data_file=None):
        self.retrieval_data_file = retrieval_data_file
        if os.path.isfile(slice_text_path):
            self.slice_text_path = slice_text_path
        else:
            self.slice_text_path = "rlsa_format_text_lin2022tosem.pkl"
        if os.path.exists(dataset_path):
            self.dataset_path = dataset_path
        else:
            self.dataset_path = "Preprocessing/ast_path/java"
        if os.path.exists(model_path):
            self.model_path = model_path
        else:
            self.model_path = "../../../../downloads/models/models--bert-base-uncased"
        if os.path.exists(bloom_path):
            self.bloom_path = bloom_path
        else:
            self.bloom_path = "../../../../downloads/models/models--bigscience--bloom-1b"
        if os.path.isfile(train_data_file):
            self.train_data_file = train_data_file
        else:
            self.train_data_file = "../datasets/patch_path_train_group_0.pkl"
        if os.path.isfile(valid_data_file):
            self.valid_data_file = valid_data_file
        else:
            self.valid_data_file = "../datasets/patch_path_test_group_0.pkl"
        if os.path.isfile(test_data_file):
            self.test_data_file = test_data_file
        else:
            self.test_data_file = "../datasets/patch_path_test_group_0.pkl"
        self.working_mode = working_mode
        self.model_save_target = model_save_target
        self.dataset_name = dataset_name
        self.predict_save_dir = os.path.join(self.model_save_target,
                                             "prediction" if self.working_mode != "test" else "prediction_test")
        self.train_script_name = "Peft/train_with_valid.yaml"
        self.test_script_name = "Peft/test.yaml"
        self.llama_factory_cli_dir = "/home/liyuning/anaconda3/envs/learningAPCA/bin/llamafactory-cli"

        if "fold" in self.model_save_target:
            self.bloom_device_id = "0"
        else:
            self.bloom_device_id = "1"

        self.use_cuda = True
        torch.cuda.empty_cache()
        self.model = AutoModel.from_pretrained(self.model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.device_ids = [0, 1]
        self.model = torch.nn.DataParallel(self.model, device_ids=self.device_ids)
        self.model.eval()

        self.max_path_length = 100
        self.max_context_length = 160

        self.terminal_embed_size = 128
        self.path_embed_size = 128
        self.encode_size = 160
        self.path_rnn_size = 128
        self.weight_size = 256
        self.hidden_size = 256
        self.rnn_dropout = 0.6
        self.dropout_prob = 0.46
        self.subtoken_path = os.path.join(self.dataset_path, "subtoken_dict_stem.csv")
        self.node_dict_path = os.path.join(self.dataset_path, "node_types.csv")
        self.node_length = 16
        self.n_hidden_layers = 3
        self.terminal_length = 5
        self.shuffle_variable_indexes = False
        self.use_bi_rnn = True
        self.rnn_num_layers = 1

        self.reader = None
        self.terminal_count = None
        self.path_count = None
        self.node_count = None
        self.builder = None

        self.InitReader()

        self.code2seq = CACHEEmbeddingModel(
            max_path_length=self.max_path_length,
            max_context_length=self.max_context_length,
            terminal_count=self.terminal_count,
            terminal_embed_size=self.terminal_embed_size,
            node_count=self.node_count,
            path_embed_size=self.path_embed_size,
            encode_size=self.encode_size,
            hidden_size=self.hidden_size,
            path_rnn_size=self.path_rnn_size,
            rnn_num_layers=self.rnn_num_layers,
            rnn_dropout=self.rnn_dropout,
            dropout_prob=self.dropout_prob,
            n_hidden_layers=self.n_hidden_layers
        ).to(self.device)
        self.code2seq.eval()

        self.max_length = 512
        self.num_classes = 1
        self.train_batch_size = 16
        self.test_batch_size = 1
        self.batch_size = 64

        self.slice_text_dict = None

        self.train_patches = None
        self.train_patches_ast = None
        self.train_labels = None
        self.valid_patches = None
        self.valid_patches_ast = None
        self.valid_labels = None
        self.test_patches = None
        self.test_patches_ast = None
        self.test_labels = None

        self.train_buggy_text = None
        self.train_patched_text = None
        self.valid_buggy_text = None
        self.valid_patched_text = None
        self.test_buggy_text = None
        self.test_patched_text = None

        self.train_text_buggy_embeddings = None
        self.train_text_patched_embeddings = None
        self.train_text_embeddings = None
        self.valid_text_buggy_embeddings = None
        self.valid_text_patched_embeddings = None
        self.valid_text_embeddings = None
        self.test_text_buggy_embeddings = None
        self.test_text_patched_embeddings = None
        self.test_text_embeddings = None
        self.train_ast_embeddings = None
        self.valid_ast_embeddings = None
        self.test_ast_embeddings = None
        self.train_combine_embeddings = None
        self.valid_combine_embeddings = None
        self.test_combine_embeddings = None

        self.train_prompts = None
        self.valid_prompts = None
        self.test_prompts = None

        self.c2p_reflection = {}

    def LoadCACHEModel(self):
        inner_path = self.model_save_target.split('/')
        inner_path[inner_path.index("Peft")] = "CACHE"
        cache_save_target = '/'.join(inner_path)
        file_list = os.listdir(cache_save_target)
        concrete_cp = None
        for item in file_list:
            if item.startswith("checkpoint"):
                concrete_cp = item
                break
        checkpoint = torch.load(os.path.join(cache_save_target, concrete_cp))
        self.code2seq.load_state_dict(checkpoint)
        print("-------------- Load CACHE model parameter successfully! --------------")

    def InitReader(self):
        self.reader = DatasetReader(os.path.join(self.dataset_path, "path_contexts.csv"),
                                    os.path.join(self.dataset_path, "paths.csv"),
                                    os.path.join(self.dataset_path, "tokens.csv"),
                                    os.path.join(self.dataset_path, "node_types.csv"),
                                    os.path.join(self.dataset_path, "subtoken_dict_stem.csv"),
                                    shuffle_variable_indexes=self.shuffle_variable_indexes,
                                    max_path_length=self.max_path_length, max_context_length=self.max_context_length)
        self.terminal_count = self.reader.subtoken_vocab.len() + 2
        self.path_count = self.reader.path_vocab.len()
        self.node_count = self.reader.node_vocab.len() + 2

    def PrepareTextInput(self, keys):
        patched_text = []
        buggy_text = []
        for key in keys:
            p_text, b_text = self.slice_text_dict[key[0]]
            patched_text.append(p_text.lower())
            buggy_text.append(b_text.lower())
        return patched_text, buggy_text

    def PrepareData(self, train=True, test=True):
        def LoadFormatData(file_path):
            patches, labels = LoadPickleFile(file_path)
            patches_standard = []
            patches_ast = []
            c2p_name_dict = {}
            for path in patches:
                patch_path = path[0]
                cache_name = ConvertASTPatchName(patch_path)
                c2p_name_dict.update({cache_name: patch_path})
                patches_ast.append(cache_name)
                path_dirs = path[0].split('/')
                path_dirs[path_dirs.index("datasets") + 1] = "Merge"
                patches_standard.append(['/'.join(path_dirs), path[1]])
            return patches_standard, patches_ast, labels, c2p_name_dict

        self.slice_text_dict = LoadPickleFile(self.slice_text_path)
        if train:
            self.train_patches, self.train_patches_ast, self.train_labels, c2p_name_dict_train = LoadFormatData(
                self.train_data_file)
            self.valid_patches, self.valid_patches_ast, self.valid_labels, c2p_name_dict_valid = LoadFormatData(
                self.valid_data_file)
            self.c2p_reflection.update(c2p_name_dict_train)
            self.c2p_reflection.update(c2p_name_dict_valid)
            print("Train Set:", len(self.train_labels))
            print("Valid Set:", len(self.valid_labels))
            self.train_patched_text, self.train_buggy_text = self.PrepareTextInput(self.train_patches)
            self.valid_patched_text, self.valid_buggy_text = self.PrepareTextInput(self.valid_patches)
            self.builder = DatasetBuilder(self.reader, self, self.train_patches_ast, self.valid_patches_ast,
                                          self.c2p_reflection, shuffle=False)
            self.builder.init_train_dataset()
            self.builder.init_test_dataset()
            if self.shuffle_variable_indexes:
                self.builder.refresh_train_dataset()
        if test:
            self.train_patches, self.train_patches_ast, self.train_labels, c2p_name_dict_train = LoadFormatData(
                self.retrieval_data_file or self.train_data_file)
            self.test_patches, self.test_patches_ast, self.test_labels, c2p_name_dict_test = LoadFormatData(
                self.test_data_file)
            self.c2p_reflection.update(c2p_name_dict_train)
            self.c2p_reflection.update(c2p_name_dict_test)
            print("Test Set:", len(self.test_labels))
            self.test_patched_text, self.test_buggy_text = self.PrepareTextInput(self.test_patches)
            self.builder = DatasetBuilder(self.reader, self, self.train_patches_ast, self.test_patches_ast,
                                          self.c2p_reflection, shuffle=False)
            self.builder.init_test_dataset()
            if self.retrieval_data_file:
                self.builder.init_train_dataset(num_workers=1)
                self.retrieval_patched_text, self.retrieval_buggy_text = self.PrepareTextInput(self.train_patches)
            if self.shuffle_variable_indexes:
                self.builder.refresh_train_dataset()

    def TextEmbedding(self, text):
        embeddings = []
        i = 0
        while i * self.batch_size < len(text):
            batched_text = text[i * self.batch_size:(i + 1) * self.batch_size]
            with torch.no_grad():
                enc = self.tokenizer(batched_text, return_tensors='pt', truncation=True, padding=True,
                                     max_length=self.max_length)

                enc = {k: v.to(self.device) for k, v in enc.items()}

                out = self.model(**enc).last_hidden_state  # [N, L, H]

                mask = enc['attention_mask'].unsqueeze(-1).type_as(out)  # [N, L, 1]

                emb = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)  # [N, H]

                embeddings.append(emb)
                i += 1

        embeddings = torch.cat(embeddings, dim=0)

        embeddings = embeddings.cpu().numpy()

        return embeddings

    def ASTEmbedding(self, data_loader):
        embeddings = []
        self.code2seq.eval()
        with torch.no_grad():
            for i_batch, sample_batched in enumerate(data_loader):
                starts = sample_batched['starts'].to(self.device)
                paths = sample_batched['paths'].to(self.device)
                ends = sample_batched['ends'].to(self.device)
                paths_length = sample_batched['paths_length'].to(self.device)
                embedding = self.code2seq.forward(starts, paths, ends, paths_length)
                embeddings.append(embedding)
        embeddings = torch.cat(embeddings, dim=0)
        embeddings = embeddings.cpu().numpy()
        embeddings = [np.array(embeddings[i]) for i in range(embeddings.shape[0])]
        return embeddings

    def GetEmbeddings(self, train=True, test=True):
        if train:
            self.train_text_buggy_embeddings = self.TextEmbedding(self.train_buggy_text)
            self.train_text_patched_embeddings = self.TextEmbedding(self.train_patched_text)
            self.train_text_embeddings = GetCrossFeatures(self.train_text_buggy_embeddings,
                                                          self.train_text_patched_embeddings)
            self.valid_text_buggy_embeddings = self.TextEmbedding(self.valid_buggy_text)
            self.valid_text_patched_embeddings = self.TextEmbedding(self.valid_patched_text)
            self.valid_text_embeddings = GetCrossFeatures(self.valid_text_buggy_embeddings,
                                                          self.valid_text_patched_embeddings)
            self.train_ast_embeddings = self.ASTEmbedding(DataLoader(self.builder.train_dataset,
                                                          batch_size=self.batch_size))
            self.valid_ast_embeddings = self.ASTEmbedding(DataLoader(self.builder.test_dataset,
                                                                     batch_size=self.batch_size))
            self.train_combine_embeddings = [np.concatenate([a, b]) for a, b in
                                             zip(self.train_text_embeddings, self.train_ast_embeddings)]
            self.valid_combine_embeddings = [np.concatenate([a, b]) for a, b in
                                             zip(self.valid_text_embeddings, self.valid_ast_embeddings)]
        if test:
            self.test_text_buggy_embeddings = self.TextEmbedding(self.test_buggy_text)
            self.test_text_patched_embeddings = self.TextEmbedding(self.test_patched_text)
            self.test_text_embeddings = GetCrossFeatures(self.test_text_buggy_embeddings,
                                                         self.test_text_patched_embeddings)
            self.test_ast_embeddings = self.ASTEmbedding(DataLoader(self.builder.test_dataset,
                                                                    batch_size=self.batch_size))
            self.test_combine_embeddings = [np.concatenate([a, b]) for a, b in
                                            zip(self.test_text_embeddings, self.test_ast_embeddings)]

            if self.retrieval_data_file:
                query_ast = self._ast_in_patch_order(
                    self.builder.test_dataset, self.test_patches, self.test_ast_embeddings)
                self.test_combine_embeddings = [np.concatenate([a, b])
                                                for a, b in zip(self.test_text_embeddings, query_ast)]
                text = GetCrossFeatures(self.TextEmbedding(self.retrieval_buggy_text),
                                        self.TextEmbedding(self.retrieval_patched_text))
                dataset = self.builder.train_dataset
                embeddings = self.ASTEmbedding(DataLoader(dataset, batch_size=self.batch_size))
                ast = self._ast_in_patch_order(dataset, self.train_patches, embeddings)
                self.retrieval_embeddings = [np.concatenate([a, b]) for a, b in zip(text, ast)]

    @staticmethod
    def _ast_in_patch_order(dataset, patches, embeddings):
        def merge_key(path):
            parts = str(path).replace(chr(92), "/").split("/")
            return "/".join(parts[parts.index("datasets") + 2:])

        keys = [merge_key(path) for path in dataset.patch_paths]
        by_patch = dict(zip(keys, embeddings))
        patch_keys = [merge_key(patch[0]) for patch in patches]
        if len(keys) != len(embeddings) or len(keys) != len(by_patch) or set(keys) != set(patch_keys):
            raise ValueError("Expected exactly one AST embedding per patch")
        return [by_patch[key] for key in patch_keys]

    def PreparePrompts(self, train=True, test=True):
        if "group" in self.train_data_file:
            allow_same_bug = False
        else:
            allow_same_bug = True
        if train:
            self.train_prompts = BuildPrompt(self.train_patches, self.train_combine_embeddings, "Merge",  # self.dataset_name
                                             allow_same_bug=allow_same_bug)
            self.valid_prompts = BuildPrompt(self.valid_patches, self.valid_combine_embeddings, "Merge",  # self.dataset_name
                                             allow_same_bug=allow_same_bug)
        if test:
            self.test_prompts = BuildPrompt(
                self.test_patches, self.test_combine_embeddings, "Merge",
                allow_same_bug=allow_same_bug,
                retrieval_patches=self.train_patches if self.retrieval_data_file else None,
                retrieval_embeddings=self.retrieval_embeddings if self.retrieval_data_file else None,
            )

    def WriteTrainYaml(self):
        train_yaml = TRAIN_YAML_TEXT.format(
            model_name_or_path=self.bloom_path,
            output_dir=self.model_save_target
        ).strip()
        WriteFile(self.train_script_name, train_yaml)

    def WriteTestYaml(self, eval_dataset="tmp_valid_prompts"):
        test_yaml = TEST_YAML_TEXT.format(
            model_name_or_path=self.bloom_path,
            adapter_name_or_path=self.model_save_target,
            eval_dataset=eval_dataset,
            output_dir=self.predict_save_dir
        ).strip()
        WriteFile(self.test_script_name, test_yaml)

    def Train(self):
        print("-------------- start training ---------------")
        tmp_train_json = "Peft/data/tmp_train_prompts.json"
        tmp_valid_json = "Peft/data/tmp_valid_prompts.json"
        DumpJson(self.train_prompts, tmp_train_json)
        DumpJson(self.valid_prompts, tmp_valid_json)
        self.WriteTrainYaml()
        cmd = [
            # f"CUDA_VISIBLE_DEVICES={self.bloom_device_id}",
            f"{self.llama_factory_cli_dir} train",
            f"{self.train_script_name}"
        ]
        subprocess.run(' '.join(cmd), shell=True, check=True)
        print("-------------- training finished ---------------")

    def Evaluate(self, train=True):
        def ExtractCorrectness(string):
            if "Assistant" in string:
                key_word = "Assistant"
            elif "assistant" in string:
                key_word = "assistant"
            else:
                for i in range(len(string)-1, -1, -1):
                    if string[i].isdigit():
                        return int(string[i])
                return -1
            start = string.index(key_word) + len(key_word)
            while start < len(string) and not string[start].isdigit():
                start += 1
            if start == len(string):
                return -1
            else:
                return int(string[start])

        def LoadPredictions(out_dir):
            preds = []
            corresponding_labels = []
            input_prompts = []
            skipped_index = []
            content_lines = ReadFileContent(out_dir, content="line")
            for index, line in enumerate(content_lines):
                item = json.loads(line)
                pred = ExtractCorrectness(item["predict"])
                prompt = item["prompt"]
                if pred in [0, 1]:
                    preds.append(pred)
                    label = ExtractCorrectness(item["label"])
                    corresponding_labels.append(label)
                    input_prompts.append(prompt)
                else:
                    skipped_index.append(index)
                    print(f"Warning: Illegal prediction in prompt:\n{item['prompt']}\nThe prediction: {item['predict']}")
            return corresponding_labels, preds, input_prompts, skipped_index

        if train:
            prompts = self.valid_prompts
            tmp_json = "Peft/data/tmp_valid_prompts.json"
            patches = [patch[0] for patch in self.valid_patches]
        else:
            prompts = self.test_prompts
            tmp_json = "Peft/data/tmp_test_prompts.json"
            patches = [patch[0] for patch in self.test_patches]

        DumpJson(prompts, tmp_json)
        self.WriteTestYaml(os.path.basename(tmp_json).split('.')[0])

        cmd = [
            f"CUDA_VISIBLE_DEVICES={self.bloom_device_id}",
            f"{self.llama_factory_cli_dir} train",
            f"{self.test_script_name}"
        ]

        subprocess.run(" ".join(cmd), shell=True, check=True)

        labels, y_pred, y_prompts, skipped_i = LoadPredictions(
            os.path.join(self.predict_save_dir, "generated_predictions.jsonl"))

        assert len(prompts) == len(patches)
        final_patches = []
        for i in range(len(patches)):
            if i not in skipped_i:
                final_patches.append(patches[i])
        return evl(labels, y_pred, return_raw=True), final_patches

    def RunTrainPipeline(self):
        self.PrepareData(test=False)
        self.LoadCACHEModel()
        self.GetEmbeddings(test=False)
        self.PreparePrompts(test=False)
        self.Train()
        return self.Evaluate()

    def RunTestPipeline(self):
        self.PrepareData(train=False)
        self.LoadCACHEModel()
        self.GetEmbeddings(train=False)
        self.PreparePrompts(train=False)
        return self.Evaluate(train=False)
