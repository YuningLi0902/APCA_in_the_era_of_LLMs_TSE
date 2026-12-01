import os
import pickle
import re
import subprocess
from tqdm import *

if __name__ == '__main__':
    d4j_project_dir = "../../Defects4J_projects"
    coverage_file_name = "test_coverage.txt"
    stack_file_name = "failing_tests"
    frag_pattern = re.compile(r"---[^\n]*(?:\n(?!---).*)*")
    def_pattern = re.compile(r'\[METHOD\]:(.*?)\[DEFINITION RANGE\]', re.DOTALL)
    intermediate_paths = ["src/test/java", "src/test", "test", "test/java", "src/tests/java", "src/tests", "tests", "tests/java"]
    llm4patchcorrect_enhance_info = dict()
    sub_dirs = os.listdir(d4j_project_dir)
    for step in tqdm(range(len(sub_dirs))):
        proj_dir = sub_dirs[step]
        root_dir = os.path.join(d4j_project_dir, proj_dir)
        with open(os.path.join(root_dir, stack_file_name), "r") as sf:
            sf_content = sf.read()
            fragments = frag_pattern.findall(sf_content)
            test_infos = []
            for frag in fragments:
                frag_lines = frag.split('\n')
                for i in range(len(frag_lines)):
                    if "invoke0(Native Method)" in frag_lines[i]:
                        break
                if i < len(frag_lines) - 1:
                    target_info = frag_lines[i-1].split(' ')[1].split('(')[0]
                    failing_test_link = '/'.join(target_info.split('.')[:-1]) + ".java"
                    failing_test_name = target_info.split('.')[-1]
                else:
                    failing_test_link = frag_lines[0].split("::")[0][4:].replace('.', '/') + ".java"
                    failing_test_name = frag_lines[0].split("::")[1]
                for ip in intermediate_paths:
                    test_case_file = os.path.join(root_dir, ip, failing_test_link)
                    if os.path.exists(test_case_file):
                        break
                assert os.path.exists(test_case_file)
                stdout = subprocess.run(
                    ["java", "-jar", "../../JavaFileExtractor.jar", "-path", test_case_file, "-definitionByName",
                     failing_test_name, "-removeDocstring"],
                    stdout=subprocess.PIPE, env={'PATH': '/usr/bin/'}).stdout
                try:
                    definitions_output = stdout.decode('utf-8')
                except UnicodeDecodeError:
                    definitions_output = stdout.decode('iso-8859-1')
                failing_test = def_pattern.findall(definitions_output)[0].strip()
                bug_info = frag_lines[1]
                execution_traces = '\n'.join(frag_lines[2:])
                test_infos.append([failing_test, bug_info, execution_traces])
        with open(os.path.join(root_dir, coverage_file_name), "r") as cf:
            cf_lines = [line.strip() for line in cf.readlines()]
            coverage_info = '\n'.join(cf_lines)
        llm4patchcorrect_enhance_info.update({'-'.join(proj_dir.split('_')[1:]): [test_infos, coverage_info]})
    saved_info_dir = "../../datasets/llm4patchcorrect_d4j12_enhance_info.pkl"
    with open(saved_info_dir, "wb") as f:
        pickle.dump(llm4patchcorrect_enhance_info, f)
