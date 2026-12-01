import json
import os
import shutil
import subprocess
import pickle

codeDescriptionFeatures = ['P4J_SRC_ABST_V_AF', 'P4J_SRC_ASSIGN_CONST_AF', 'P4J_SRC_ASSIGN_LHS_AF',
                           'P4J_SRC_ASSIGN_ZERO_AF', 'P4J_SRC_CALLEE_AF', 'P4J_SRC_CALL_ARGUMENT_AF',
                           'P4J_SRC_CHANGED_AF', 'P4J_SRC_DEREF_AF', 'P4J_SRC_FUNC_ARGUMENT_VF',
                           'P4J_SRC_GLOBAL_VARIABLE_VF', 'P4J_SRC_INDEX_AF', 'P4J_SRC_INSERT_CONTROL_RF',
                           'P4J_SRC_INSERT_GUARD_RF', 'P4J_SRC_INSERT_STMT_RF', 'P4J_SRC_LOCAL_VARIABLE_VF',
                           'P4J_SRC_MEMBER_ACCESS_AF', 'P4J_SRC_MEMBER_VF', 'P4J_SRC_MODIFIED_SIMILAR_VF',
                           'P4J_SRC_MODIFIED_VF', 'P4J_SRC_NONZERO_CONST_VF', 'P4J_SRC_OP_ADD_AF',
                           'P4J_SRC_OP_DIV_AF', 'P4J_SRC_OP_EQ_AF', 'P4J_SRC_OP_GE_AF', 'P4J_SRC_OP_GT_AF',
                           'P4J_SRC_OP_LE_AF', 'P4J_SRC_OP_LT_AF', 'P4J_SRC_OP_MOD_AF', 'P4J_SRC_OP_MUL_AF',
                           'P4J_SRC_OP_NE_AF', 'P4J_SRC_OP_SUB_AF', 'P4J_SRC_REMOVE_PARTIAL_IF',
                           'P4J_SRC_REMOVE_STMT', 'P4J_SRC_REMOVE_WHOLE_BLOCK', 'P4J_SRC_REMOVE_WHOLE_IF',
                           'P4J_SRC_REPLACE_COND_RF', 'P4J_SRC_REPLACE_STMT_RF', 'P4J_SRC_R_STMT_ASSIGN_AF',
                           'P4J_SRC_R_STMT_CALL_AF', 'P4J_SRC_R_STMT_COND_AF', 'P4J_SRC_R_STMT_CONTROL_AF',
                           'P4J_SRC_SIZE_LITERAL_VF', 'P4J_SRC_STMT_ASSIGN_AF', 'P4J_SRC_STMT_CALL_AF',
                           'P4J_SRC_STMT_COND_AF', 'P4J_SRC_STMT_CONTROL_AF', 'P4J_SRC_STMT_LABEL_AF',
                           'P4J_SRC_STMT_LOOP_AF', 'P4J_SRC_STRING_LITERAL_VF', 'P4J_SRC_UOP_DEC_AF',
                           'P4J_SRC_UOP_INC_AF', 'P4J_SRC_ZERO_CONST_VF', 'P4J_FORMER_ABST_V_AF',
                           'P4J_FORMER_ASSIGN_CONST_AF', 'P4J_FORMER_ASSIGN_LHS_AF', 'P4J_FORMER_ASSIGN_ZERO_AF',
                           'P4J_FORMER_CALLEE_AF', 'P4J_FORMER_CALL_ARGUMENT_AF', 'P4J_FORMER_CHANGED_AF',
                           'P4J_FORMER_DEREF_AF', 'P4J_FORMER_FUNC_ARGUMENT_VF', 'P4J_FORMER_GLOBAL_VARIABLE_VF',
                           'P4J_FORMER_INDEX_AF', 'P4J_FORMER_INSERT_CONTROL_RF', 'P4J_FORMER_INSERT_GUARD_RF',
                           'P4J_FORMER_INSERT_STMT_RF', 'P4J_FORMER_LOCAL_VARIABLE_VF',
                           'P4J_FORMER_MEMBER_ACCESS_AF', 'P4J_FORMER_MEMBER_VF', 'P4J_FORMER_MODIFIED_SIMILAR_VF',
                           'P4J_FORMER_MODIFIED_VF', 'P4J_FORMER_NONZERO_CONST_VF', 'P4J_FORMER_OP_ADD_AF',
                           'P4J_FORMER_OP_DIV_AF', 'P4J_FORMER_OP_EQ_AF', 'P4J_FORMER_OP_GE_AF',
                           'P4J_FORMER_OP_GT_AF', 'P4J_FORMER_OP_LE_AF', 'P4J_FORMER_OP_LT_AF',
                           'P4J_FORMER_OP_MOD_AF', 'P4J_FORMER_OP_MUL_AF', 'P4J_FORMER_OP_NE_AF',
                           'P4J_FORMER_OP_SUB_AF', 'P4J_FORMER_REMOVE_PARTIAL_IF', 'P4J_FORMER_REMOVE_STMT',
                           'P4J_FORMER_REMOVE_WHOLE_BLOCK', 'P4J_FORMER_REMOVE_WHOLE_IF',
                           'P4J_FORMER_REPLACE_COND_RF', 'P4J_FORMER_REPLACE_STMT_RF',
                           'P4J_FORMER_R_STMT_ASSIGN_AF', 'P4J_FORMER_R_STMT_CALL_AF', 'P4J_FORMER_R_STMT_COND_AF',
                           'P4J_FORMER_R_STMT_CONTROL_AF', 'P4J_FORMER_SIZE_LITERAL_VF',
                           'P4J_FORMER_STMT_ASSIGN_AF', 'P4J_FORMER_STMT_CALL_AF', 'P4J_FORMER_STMT_COND_AF',
                           'P4J_FORMER_STMT_CONTROL_AF', 'P4J_FORMER_STMT_LABEL_AF', 'P4J_FORMER_STMT_LOOP_AF',
                           'P4J_FORMER_STRING_LITERAL_VF', 'P4J_FORMER_UOP_DEC_AF', 'P4J_FORMER_UOP_INC_AF',
                           'P4J_FORMER_ZERO_CONST_VF', 'P4J_LATER_ABST_V_AF', 'P4J_LATER_ASSIGN_CONST_AF',
                           'P4J_LATER_ASSIGN_LHS_AF', 'P4J_LATER_ASSIGN_ZERO_AF', 'P4J_LATER_CALLEE_AF',
                           'P4J_LATER_CALL_ARGUMENT_AF', 'P4J_LATER_CHANGED_AF', 'P4J_LATER_DEREF_AF',
                           'P4J_LATER_FUNC_ARGUMENT_VF', 'P4J_LATER_GLOBAL_VARIABLE_VF', 'P4J_LATER_INDEX_AF',
                           'P4J_LATER_INSERT_CONTROL_RF', 'P4J_LATER_INSERT_GUARD_RF', 'P4J_LATER_INSERT_STMT_RF',
                           'P4J_LATER_LOCAL_VARIABLE_VF', 'P4J_LATER_MEMBER_ACCESS_AF', 'P4J_LATER_MEMBER_VF',
                           'P4J_LATER_MODIFIED_SIMILAR_VF', 'P4J_LATER_MODIFIED_VF', 'P4J_LATER_NONZERO_CONST_VF',
                           'P4J_LATER_OP_ADD_AF', 'P4J_LATER_OP_DIV_AF', 'P4J_LATER_OP_EQ_AF', 'P4J_LATER_OP_GE_AF',
                           'P4J_LATER_OP_GT_AF', 'P4J_LATER_OP_LE_AF', 'P4J_LATER_OP_LT_AF', 'P4J_LATER_OP_MOD_AF',
                           'P4J_LATER_OP_MUL_AF', 'P4J_LATER_OP_NE_AF', 'P4J_LATER_OP_SUB_AF',
                           'P4J_LATER_REMOVE_PARTIAL_IF', 'P4J_LATER_REMOVE_STMT', 'P4J_LATER_REMOVE_WHOLE_BLOCK',
                           'P4J_LATER_REMOVE_WHOLE_IF', 'P4J_LATER_REPLACE_COND_RF', 'P4J_LATER_REPLACE_STMT_RF',
                           'P4J_LATER_R_STMT_ASSIGN_AF', 'P4J_LATER_R_STMT_CALL_AF', 'P4J_LATER_R_STMT_COND_AF',
                           'P4J_LATER_R_STMT_CONTROL_AF', 'P4J_LATER_SIZE_LITERAL_VF', 'P4J_LATER_STMT_ASSIGN_AF',
                           'P4J_LATER_STMT_CALL_AF', 'P4J_LATER_STMT_COND_AF', 'P4J_LATER_STMT_CONTROL_AF']
repairPatternFeatures = ['wrapsLoop', 'wrapsTryCatch', 'wrapsIfElse', 'wrongMethodRef', 'constChange',
                         'unwrapIfElse', 'unwrapTryCatch', 'expArithMod', 'codeMove', 'expLogicExpand',
                         'condBlockOthersAdd', 'wrapsElse', 'wrapsMethod', 'wrongVarRef', 'condBlockRem',
                         'unwrapMethod', 'singleLine', 'missNullCheckP', 'missNullCheckN', 'condBlockExcAdd',
                         'notClassified', 'copyPaste', 'condBlockRetAdd', 'expLogicReduce', 'expLogicMod',
                         'wrapsIf']
contextualSyntacticFeatures = ['S10_METHOD_CALL_WITH_NULL_GUARD', 'S11_FAULTY_CLASS_EXCEPTION_TYPE',
                               'S12_METHOD_CALL_WITH_TRY_CATCH', 'S13_TYPE_OF_FAULTY_STATEMENT_AFTER_1',
                               'S13_TYPE_OF_FAULTY_STATEMENT_AFTER_2', 'S13_TYPE_OF_FAULTY_STATEMENT_AFTER_3',
                               'S13_TYPE_OF_FAULTY_STATEMENT_BEFORE_1', 'S13_TYPE_OF_FAULTY_STATEMENT_BEFORE_2',
                               'S13_TYPE_OF_FAULTY_STATEMENT_BEFORE_3', 'S14_TYPE_OF_FAULTY_STATEMENT_PARENT',
                               'S15_HAS_OBJECTIVE_METHOD_CALL', 'S16_HAS_Invocations_Prone_Exception',
                               'S18_In_Synchronized_Method', 'S1_LOCAL_VAR_NOT_ASSIGNED', 'S1_LOCAL_VAR_NOT_USED',
                               'S2_SIMILAR_OBJECT_TYPE_WITH_NORMAL_GUARD', 'S2_SIMILAR_OBJECT_TYPE_WITH_NULL_GUARD',
                               'S3_TYPE_OF_FAULTY_STATEMENT', 'S4_Field_NOT_ASSIGNED', 'S4_Field_NOT_USED',
                               'S5_SIMILAR_PRIMITIVE_TYPE_WITH_NORMAL_GUARD',
                               'S5_SIMILAR_PRIMITIVE_TYPE_WITH_NULL_GUARD', 'S6_METHOD_THROWS_EXCEPTION',
                               'S7_OBJECT_USED_IN_ASSIGNMENT', 'S8_PRIMITIVE_USED_IN_ASSIGNMENT',
                               'S9_METHOD_CALL_WITH_NORMAL_GUARD']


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


def ExtractJsonFeatures(json_file):
    try:
        with open(json_file, 'r') as currentfile:
            data = json.load(currentfile)
            json_file_id = data['id']
            home_dir = data['files'][0]['features']
            last_index = -1
            CDFeatures = []
            for i in range(len(home_dir)):
                _, CDFeature_dict = next(iter(home_dir[i].items()))
                if '/' in _:
                    last_index = i - 1
                    for feature in codeDescriptionFeatures:
                        CDFeatures.append(CDFeature_dict[feature] if feature in CDFeature_dict.keys() else '')
                    break
            assert CDFeatures != []

            RPFeatures = []
            for i in range(len(home_dir)):
                _, RPFeature_dict = next(iter(home_dir[i].items()))
                if _ == "repairPatterns":
                    for feature in repairPatternFeatures:
                        RPFeatures.append(RPFeature_dict[feature])
                    break
            assert RPFeatures != []

            CSFeatures = []
            CSFeature_dict = home_dir[last_index]
            for feature in contextualSyntacticFeatures:
                CSFeatures.append(CSFeature_dict[feature] if feature in CSFeature_dict.keys() else '')
            assert CSFeatures != []

            return [[codeDescriptionFeatures, CDFeatures],
                    [repairPatternFeatures, RPFeatures],
                    [contextualSyntacticFeatures, CSFeatures]]
    except Exception as e:
        print(f"The json file named '{json_file}' fails to be extracted, because: {e}")
        return None


def PrepareODSJson():
    # source_dir = "../../datasets/Lin2022TOSEM/"
    source_dir = "../../datasets/Merge/"
    sub_dir = ["correct", "overfitting"]
    file_dir = os.path.join(source_dir, "patches")
    # target_json_directory = "ODS_features_lin2022tosem"
    target_json_directory = "ODS_features_merge"

    patch_files = []
    for sub in sub_dir:
        dataset_root_dir = os.path.join(source_dir, sub)
        for root, dirs, files in os.walk(dataset_root_dir):
            for file in files:
                if file.endswith(".patch"):
                    patch_files.append(os.path.join(root, file))
    for patch in patch_files:
        apr, tool, project, bug_id, patch_id = ParseInfo(patch)
        if "correct" in patch:
            correctness = "correct"
        else:
            correctness = "overfitting"
        file_out_path = file_dir + '/' + correctness + '/files/' + tool + '/' + '_'.join(
            [tool, project, str(bug_id)]) + '/' + apr + '_' + str(patch_id)
        file_counter = 0
        exit_flag = False
        while not exit_flag:
            exit_flag = True
            temp_directory = 'pairsD4j/' + '_'.join([project, str(bug_id)]) + '/' + '_'.join([apr, str(patch_id)])
            if os.path.exists(temp_directory):
                shutil.rmtree(temp_directory)
            os.makedirs(temp_directory)
            for java_file in os.listdir(file_out_path):
                if java_file.endswith("{}.java".format(file_counter)):
                    exit_flag = False
                    target_file_name = '_'.join([project, str(bug_id), apr, str(patch_id)])
                    if java_file.startswith("buggy"):
                        target_file_name += "_s.java"
                    elif java_file.startswith("tool"):
                        target_file_name += "_t.java"
                    assert target_file_name.endswith(".java")
                    source_file = os.path.join(file_out_path, java_file)
                    target_file = os.path.join(temp_directory, target_file_name)
                    shutil.copy2(source_file, target_file)
            cmd = '/home/liyuning/downloads/jdk-17.0.11/bin/java ' \
                  '-classpath coming-0-SNAPSHOT-jar-with-dependencies.jar fr.inria.coming.main.ComingMain ' \
                  '-mode features -parameters cross:false -input files -location pairsD4j -output ./out'
            if len(os.listdir(temp_directory)) == 2:
                try:
                    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=True,
                                          encoding='utf-8') as p:
                        output, errors = p.communicate(timeout=500)
                except Exception as e:
                    print(e)
                feature_dir = "/".join(
                    [target_json_directory, correctness, "_".join([apr, str(patch_id)]), project])
                if not os.path.exists(feature_dir):
                    os.makedirs(feature_dir)
                source_json = os.path.join("./out", os.listdir("./out")[0])
                target_json = os.path.join(feature_dir, "_".join(
                    [project, str(bug_id), apr, str(patch_id), str(file_counter)]) + ".json")
                shutil.copy2(source_json, target_json)
                shutil.rmtree("./out")
            file_counter += 1
            shutil.rmtree("./pairsD4j")


def SaveFeatures2Pickle():
    # source_dir = "../../datasets/Lin2022TOSEM/"
    source_dir = "../../datasets/Merge/"
    sub_dir = ["correct", "overfitting"]
    # target_json_directory = "ODS_features_lin2022tosem"
    target_json_directory = "ODS_features_merge"

    patch_files = []
    for sub in sub_dir:
        dataset_root_dir = os.path.join(source_dir, sub)
        for root, dirs, files in os.walk(dataset_root_dir):
            for file in files:
                if file.endswith(".patch"):
                    patch_files.append(os.path.join(root, file))
    feature_dict = {}
    for patch in patch_files:
        apr, tool, project, bug_id, patch_id = ParseInfo(patch)
        if "correct" in patch:
            correctness = "correct"
        else:
            correctness = "overfitting"
        target_json_files = []
        related_json_directory = "/".join([target_json_directory, correctness, "_".join([apr, str(patch_id)]), project])
        json_file_prefix = "_".join([project, str(bug_id), apr, str(patch_id)])
        for item in os.listdir(related_json_directory):
            if item.startswith(json_file_prefix):
                target_json_files.append(os.path.join(related_json_directory, item))
        feature_values = []
        for item in target_json_files:
            feature_values.append(ExtractJsonFeatures(item))
        feature_dict.update({patch: feature_values})
    # target_pickle_file = "ODS_202_features_lin2022tosem.pkl"
    target_pickle_file = "ODS_202_features_merge.pkl"
    with open(target_pickle_file, "wb") as f:
        pickle.dump(feature_dict, f)


if __name__ == '__main__':
    # PrepareODSJson()
    SaveFeatures2Pickle()
