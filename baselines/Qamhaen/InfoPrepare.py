import os
import sys

from pathlib import Path

from tqdm import *
from transformers import AutoTokenizer, AutoModelWithLMHead, SummarizationPipeline

import numpy as np

import nltk

# nltk.download('punkt')
from nltk.tokenize import WordPunctTokenizer

ROOT_DIR = Path(__file__).parent.parent.parent
sys.path.append(str(ROOT_DIR))
from util.FileHelper import DumpPickleFile, LoadJsonFile, LoadPickleFile
from util.PatchHelper import ExtractPatchInfo, LoadPatches


def code_trans(patch_code):
    tokenized_list = WordPunctTokenizer().tokenize(patch_code)
    tokenized_code = ' '.join(tokenized_list)
    result = pipeline([tokenized_code])[0]['summary_text']
    print(result)
    return result


def TransferPatchInput(patch_path):
    patch_text = ''
    head = ''
    content = ''
    found = False
    at_number = 0
    try:
        with open(patch_path, 'r') as f:
            for line in f:
                if line.startswith('--- ') or line.startswith('+++ '):
                    head += line
                if not found and not line.startswith('@@ '):
                    continue
                elif found:
                    if not line.startswith('@@ '):
                        content += line
                    else:
                        at_number += 1
                        patch_code_partly = content
                        # generate natural language text for patch code
                        patch_text_partly = code_trans(head + patch_code_partly)
                        patch_text += patch_text_partly + '. '
                        # end
                        content = line
                else:
                    # first @@ are found
                    if at_number == 0:
                        at_number += 1
                        found = True
                        content += line
    except Exception as e:
        print(e)
    # deal with the last @@
    patch_code_partly = content
    # generate natural language text for patch code
    patch_text_partly = code_trans(head + patch_code_partly)
    patch_text += patch_text_partly + '. '
    print(patch_text)
    return patch_text


def PrepareCommitMessage():
    existing_commit_message_path = "Defects4j_developer_commit_message.json"
    dataset_name = "Lin2022TOSEM"
    target_save_name = "patch_message_lin2022tosem.pkl"
    result_dict = {}

    existing_commit_message = LoadJsonFile(existing_commit_message_path)

    patch_paths = LoadPatches(dataset_name, "../../datasets")
    for item in tqdm(patch_paths):
        correctness, proj, bug_id, tool = ExtractPatchInfo(item[0], dataset_name)
        key = "{}-{}".format(proj, bug_id).lower()
        if tool == "dev" and key in existing_commit_message and existing_commit_message[key].strip() != "":
            result_dict.update({item[0]: existing_commit_message[key]})
        else:
            patch_description = TransferPatchInput(item[0])
            result_dict.update({item[0]: patch_description})

    DumpPickleFile(target_save_name, result_dict)


def PrepareDeveloperNegativeSamples():
    commit_message_all_name = "patch_message_lin2022tosem.pkl"
    dataset_name = "Lin2022TOSEM"
    target_save_name = "d4j12_developer_negative_commit_message_samples.pkl"
    slide_step = 42
    cm_dict = LoadPickleFile(commit_message_all_name)
    developer_keys = []
    developer_values = []
    for key, value in cm_dict.items():
        correctness, proj, bug_id, tool = ExtractPatchInfo(key, dataset_name)
        if tool == "dev":
            developer_keys.append(key)
            developer_values.append(value)
    developer_values = developer_values[slide_step:] + developer_values[:slide_step]
    DumpPickleFile(target_save_name, dict(zip(developer_keys, developer_values)))


if __name__ == '__main__':
    os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
    model_path = "../../../../downloads/models/models--sebis--codetrans-large"
    pipeline = SummarizationPipeline(
        model=AutoModelWithLMHead.from_pretrained(model_path),
        tokenizer=AutoTokenizer.from_pretrained(model_path),
        device=0
    )
    PrepareCommitMessage()

    PrepareDeveloperNegativeSamples()
