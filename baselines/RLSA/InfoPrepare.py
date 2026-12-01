import os
import pickle
import re
import subprocess
from tqdm import *

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).parent.parent.parent
sys.path.append(str(ROOT_DIR))

from util.FileHelper import DumpPickleFile
from util.PatchHelper import LoadPatches
from util.PatchHelper import ExtractPatchContentAPPTStyle, GetFileModifiedPosition, FormatPlainPatchText
from util.OSHelper import SubprocessRun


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


def ConvertTextPatchName(source, dataset_name="Lin2022TOSEM"):
    if "correct" in source:
        path_prefix = "patches/correct/files"
    elif "overfitting" in source:
        path_prefix = "patches/overfitting/files"
    else:
        return None
    sec_dir = source.split('/')
    name_index = sec_dir.index(dataset_name)
    prefix = os.path.join('/'.join(sec_dir[:name_index + 1]), path_prefix)
    apr, tool, project, bug_id, patch_id = ParseInfo(source)
    inner_path = '/'.join([tool, '_'.join([tool, project, str(bug_id)]), '_'.join([apr, str(patch_id)])])
    whole_path = os.path.join(prefix, inner_path)
    return whole_path


def GetContext(line_number_list, file_path):
    if len(line_number_list) == 0:
        return ""
    cmd_def = ["java", "-jar", "../JavaFileExtractor.jar", "-path", file_path, "-sliceFunctionByIdentifierWithinRange",
               "-useIndividualLines", ','.join([str(item) for item in line_number_list])]
    output = SubprocessRun(cmd_def, {'PATH': '/home/liyuning/downloads/jdk-21.0.6/bin/'})
    return output


def GetTextInput(patch, method_path):
    line_numbers = GetFileModifiedPosition(patch[1])
    flatten_add_lines = [item[0] for item in line_numbers]
    flatten_del_lines = [item[1] for item in line_numbers]
    patched_snippets = []
    buggy_snippets = []
    for i in range(len(flatten_add_lines)):
        file_path = os.path.join(method_path, "tool-patch-{}.java".format(str(i)))
        patched_snippets.append(GetContext(flatten_add_lines[i], file_path))
    for i in range(len(flatten_del_lines)):
        file_path = os.path.join(method_path, "buggy-{}.java".format(str(i)))
        buggy_snippets.append(GetContext(flatten_del_lines[i], file_path))

    flatten_patched_snippets = '\n'.join(patched_snippets)
    flatten_buggy_snippets = '\n'.join(buggy_snippets)
    return flatten_patched_snippets, flatten_buggy_snippets


def PrepareTextInput(original_patches, method_patches):
    assert len(original_patches) == len(method_patches)
    patched_snippets_list = []
    buggy_snippets_list = []
    for i in tqdm(range(len(original_patches))):
        flatten_patched_snippets, flatten_buggy_snippets = GetTextInput(original_patches[i], method_patches[i])
        flatten_patched_snippets = FormatPlainPatchText(flatten_patched_snippets)
        flatten_buggy_snippets = FormatPlainPatchText(flatten_buggy_snippets)
        if flatten_patched_snippets.strip() == "" or flatten_buggy_snippets.strip() == "":
            buggy_text_list, patched_text_list = ExtractPatchContentAPPTStyle([original_patches[i][0]])
            if flatten_patched_snippets.strip() == "":
                flatten_patched_snippets = patched_text_list[0]
            if flatten_buggy_snippets.strip() == "":
                flatten_buggy_snippets = buggy_text_list[0]
        patched_snippets_list.append(flatten_patched_snippets)
        buggy_snippets_list.append(flatten_buggy_snippets)
    return patched_snippets_list, buggy_snippets_list


def main():
    # target_dir = "rlsa_format_text_lin2022tosem.pkl"
    # dataset_name = "Lin2022TOSEM"
    target_dir = "rlsa_format_text_merge.pkl"
    dataset_name = "Merge"
    patch_paths = LoadPatches(dataset_name, "../../datasets")
    patches_text_paths = [ConvertTextPatchName(path[0], dataset_name=dataset_name) for path in patch_paths]
    patched_text, buggy_text = PrepareTextInput(patch_paths, patches_text_paths)
    format_patch_paths = [item[0][3:] for item in patch_paths]
    DumpPickleFile(target_dir, dict(zip(format_patch_paths, zip(patched_text, buggy_text))))


if __name__ == '__main__':
    main()
