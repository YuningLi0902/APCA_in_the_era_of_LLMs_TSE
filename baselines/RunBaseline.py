import argparse
import os
import shutil
import sys

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
from util.EvalHelper import calculate_metrics
from util.FileHelper import XlsxWriterSave


def GetBaselineMethod(baseline_name):
    if baseline_name == "Tian20":
        from Tian20.Tian20Model import Tian20Model
        return Tian20Model
    elif baseline_name == "APPT":
        from APPT.APPTModel import APPTModel
        return APPTModel
    elif baseline_name == "ODS":
        from ODS.ODSModel import ODSModel
        return ODSModel
    elif baseline_name == "CACHE":
        from CACHE.CACHEModel import CACHEModel
        return CACHEModel
    elif baseline_name == "LLM4PatchCorrect":
        from LLM4PatchCorrect.LLM4PatchCorrectModel import LLM4PatchCorrectModel
        return LLM4PatchCorrectModel
    elif baseline_name == "PANTHER":
        from PANTHER.PANTHERModel import PANTHERModel
        return PANTHERModel
    elif baseline_name == "Quatrain":
        from Quatrain.QuatrainModel import QuatrainModel
        return QuatrainModel
    elif baseline_name == "Qamhaen":
        from Qamhaen.QamhaenModel import QamhaenModel
        return QamhaenModel
    elif baseline_name == "RLSA":
        from RLSA.RLSAModel import RLSAModel
        return RLSAModel
    elif baseline_name == "Peft":
        from Peft.PeftModel import PeftModel
        return PeftModel
    else:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=str)
    parser.add_argument("--save_target_root", type=str)
    parser.add_argument("--working_mode", type=str, default="train")
    parser.add_argument("--division_mode", type=str, default="group")
    parser.add_argument("--dataset", type=str, default="Lin2022TOSEM")  # Lin2022TOSEM, LLMPatch, Merge
    parser.add_argument("--save_detailed_result", default=False, action="store_true")
    # only work when working in test mode
    parser.add_argument("--test_model_index", type=int, default=-1)
    parser.add_argument("--test_dataset_path", type=str, default="default")  # if given, use this file as test set
    parser.add_argument("--test_dataset", type=str, default="default")  # if given, use this name as test dataset name
    # additional parameters for Tian20, APPT, LLM4PatchCorrect, PANTHER, Quatrain, Qamhaen, RLSA, and Peft
    parser.add_argument("--model_path", type=str, default="../../../downloads/models/models--bert-large-cased")
    # additional parameters for ODS
    parser.add_argument("--feature_path", type=str, default="ODS/ODS_202_features_merge.pkl")
    parser.add_argument("--dataset_for_string_key", type=str, default="../datasets/Merge_all_patches.pkl")
    parser.add_argument("--string_keys_output", type=str, default="ODS/string_keys.txt")
    # additional parameters for CACHE. RLSA, and Peft
    parser.add_argument("--ast_path", type=str, default="CACHE/Preprocessing/ast_path_merge/java")
    # additional parameters for LLM4PatchCorrect
    parser.add_argument("--retrieval_model_path", type=str,
                        default="LLM4PatchCorrect/retrieval/pretrained_retrieval_model_cls_dropout_0.15/best")
    parser.add_argument("--enhance_info_path", type=str,
                        default="LLM4PatchCorrect/llm4patchcorrect_d4j12_enhance_info.pkl")
    parser.add_argument("--offline_similar_sample_path", type=str,
                        default="LLM4PatchCorrect/offline_similar_patches_internal.json")
    # additional parameters for PANTHER
    parser.add_argument("--ods_json_root", type=str, default="ODS/ODS_features_merge")
    # additional parameters for Quatrain and Qamhaen
    parser.add_argument("--bug_report_path", type=str, default="Quatrain/clean_d4j12_bug_report.json")
    parser.add_argument("--message_path", type=str, default="Quatrain/patch_message_lin2022tosem.pkl")
    # additional parameters for RLSA and Peft
    parser.add_argument("--slice_text_path", type=str, default="RLSA/rlsa_format_text_merge.pkl")
    # additional parameters for Peft
    parser.add_argument("--bloom_path", type=str, default="/home/liyuning/downloads/models/models--bigscience--bloom-1b")

    args = parser.parse_args()

    if args.test_dataset == "default":
        args.test_dataset = args.dataset

    Method = GetBaselineMethod(args.baseline)
    assert Method is not None

    assert args.division_mode in ["fold", "group"]
    dataset_root = "../datasets/10_{}_division/".format(args.division_mode) + args.dataset
    assert os.path.exists(dataset_root)
    train_dataset_path_tpl = os.path.join(dataset_root, "patch_path_train_" + args.division_mode + "_{}.pkl")
    valid_dataset_path_tpl = test_dataset_path_tpl = os.path.join(dataset_root,
                                                                  "patch_path_test_" + args.division_mode + "_{}.pkl")

    save_base = os.path.join(args.save_target_root, args.baseline, "output", f"train_on_{args.dataset}",
                             args.division_mode)
    if args.baseline == "LLM4PatchCorrect":
        method = Method(args.model_path, args.retrieval_model_path, args.enhance_info_path,
                        args.offline_similar_sample_path, args.test_dataset)
        print("-------------- Running {} ---------------".format(args.baseline))
        result, patch_path = method.RunPredictPipeline()
        if args.save_detailed_result:
            if os.path.exists(save_base):
                shutil.rmtree(save_base)
            os.makedirs(save_base)
            XlsxWriterSave(os.path.join(save_base, "eval_result.xlsx"), zip(patch_path, result[-2], result[-1]))
    else:
        results = []
        patch_paths = []
        init_ods = False
        if args.working_mode == "test":
            if 0 <= args.test_model_index <= 9:
                range_num = 1
            else:
                range_num = 10
            g = 0
            while g < range_num:
                if range_num == 1:
                    g = args.test_model_index
                print("-------------- Running {} {} ---------------".format(args.division_mode, str(g)))
                save_root = os.path.join(save_base, str(g))
                train_dataset_path = train_dataset_path_tpl.format(str(g))
                test_data_file = args.test_dataset_path if os.path.isfile(
                    args.test_dataset_path) else test_dataset_path_tpl.format(str(g))
                result_save_target = os.path.join(save_root, "eval_result", "eval_result.xlsx")
                assert os.path.exists(save_root)
                if args.baseline in ["Tian20", "APPT"]:
                    method = Method(save_root, args.model_path,
                                    test_data_file=test_data_file
                                    )
                elif args.baseline == "ODS":
                    method = Method(save_root, args.feature_path,
                                    test_data_file=test_data_file,
                                    dataset_for_string_key=args.dataset_for_string_key,
                                    string_keys_output=args.string_keys_output
                                    )
                    if not init_ods:
                        method.PrepareStringKeys()
                        init_ods = True
                elif args.baseline == "CACHE":
                    method = Method(save_root, args.ast_path,
                                    train_data_file=train_dataset_path,
                                    test_data_file=test_data_file,
                                    )
                elif args.baseline == "PANTHER":
                    method = Method(save_root, args.ods_json_root, args.model_path,
                                    test_data_file=test_data_file,
                                    dataset_name=args.test_dataset
                                    )
                elif args.baseline == "Quatrain":
                    method = Method(save_root, args.bug_report_path, args.message_path, args.model_path,
                                    test_data_file=test_data_file,
                                    dataset_name=args.test_dataset
                                    )
                elif args.baseline == "Qamhaen":
                    method = Method(save_root, args.bug_report_path, args.message_path,
                                    args.model_path,
                                    test_data_file=test_data_file,
                                    dataset_name=args.test_dataset
                                    )
                elif args.baseline == "RLSA":
                    method = Method(save_root, args.slice_text_path, args.ast_path, args.model_path,
                                    train_data_file=train_dataset_path,
                                    test_data_file=test_data_file,
                                    dataset_name=args.test_dataset
                                    )
                elif args.baseline == "Peft":
                    # RQ2 uses the early benchmark as the labeled retrieval corpus.
                    retrieval_data_file = None
                    if args.dataset == "Lin2022TOSEM" and args.test_dataset_path != "default":
                        if not os.path.isfile(args.test_dataset_path):
                            parser.error(f"Test dataset not found: {args.test_dataset_path}")
                        retrieval_data_file = str(ROOT_DIR / "datasets" / "Lin2022TOSEM_all_patches.pkl")
                    method = Method(save_root, args.slice_text_path, args.ast_path, args.model_path, args.bloom_path,
                                    train_data_file=train_dataset_path,
                                    test_data_file=test_data_file,
                                    dataset_name=args.test_dataset,
                                    working_mode=args.working_mode,
                                    retrieval_data_file=retrieval_data_file
                                    )
                else:
                    method = Method(save_root, test_data_file=test_data_file)
                result, patch_path = method.RunTestPipeline()
                results.append(list(result))
                patch_paths.append(patch_path)
                if args.save_detailed_result:
                    if os.path.exists(os.path.dirname(result_save_target)):
                        shutil.rmtree(os.path.dirname(result_save_target))
                    os.makedirs(os.path.dirname(result_save_target))
                    XlsxWriterSave(result_save_target, zip(patch_path, result[-2], result[-1]))
                del method
                g += 1
        else:
            range_num = 10
            for g in range(range_num):
                print("-------------- Running {} {} ---------------".format(args.division_mode, str(g)))
                save_root = os.path.join(save_base, str(g))
                if os.path.exists(save_root):
                    shutil.rmtree(save_root)
                os.makedirs(save_root)
                train_dataset_path = train_dataset_path_tpl.format(str(g))
                valid_dataset_path = valid_dataset_path_tpl.format(str(g))
                result_save_target = os.path.join(save_root, "eval_result", "eval_result.xlsx")
                if args.baseline in ["Tian20", "APPT"]:
                    method = Method(save_root, args.model_path,
                                    train_data_file=train_dataset_path,
                                    valid_data_file=valid_dataset_path
                                    )
                elif args.baseline == "ODS":
                    method = Method(save_root, args.feature_path,
                                    train_data_file=train_dataset_path,
                                    valid_data_file=valid_dataset_path,
                                    dataset_for_string_key=args.dataset_for_string_key,
                                    string_keys_output=args.string_keys_output
                                    )
                    if not init_ods:
                        method.PrepareStringKeys(overwrite=True)
                        init_ods = True
                elif args.baseline == "CACHE":
                    method = Method(save_root, args.ast_path,
                                    train_data_file=train_dataset_path,
                                    valid_data_file=valid_dataset_path
                                    )
                elif args.baseline == "PANTHER":
                    method = Method(save_root, args.ods_json_root, args.model_path,
                                    train_data_file=train_dataset_path,
                                    valid_data_file=valid_dataset_path,
                                    dataset_name=args.dataset
                                    )
                elif args.baseline == "Quatrain":
                    method = Method(save_root, args.bug_report_path, args.message_path,
                                    args.model_path,
                                    train_data_file=train_dataset_path,
                                    valid_data_file=valid_dataset_path,
                                    dataset_name=args.dataset
                                    )
                elif args.baseline == "Qamhaen":
                    method = Method(save_root, args.bug_report_path, args.message_path,
                                    args.model_path,
                                    train_data_file=train_dataset_path,
                                    valid_data_file=valid_dataset_path,
                                    dataset_name=args.dataset
                                    )
                elif args.baseline == "RLSA":
                    method = Method(save_root, args.slice_text_path, args.ast_path, args.model_path,
                                    train_data_file=train_dataset_path,
                                    valid_data_file=valid_dataset_path,
                                    dataset_name=args.dataset
                                    )
                elif args.baseline == "Peft":
                    method = Method(save_root, args.slice_text_path, args.ast_path, args.model_path, args.bloom_path,
                                    train_data_file=train_dataset_path,
                                    valid_data_file=valid_dataset_path,
                                    dataset_name=args.dataset,
                                    working_mode=args.working_mode
                                    )
                else:
                    method = Method(save_root,
                                    train_data_file=train_dataset_path,
                                    valid_data_file=valid_dataset_path
                                    )
                result, patch_path = method.RunTrainPipeline()
                results.append(list(result))
                patch_paths.append(patch_path)
                if args.save_detailed_result:
                    if os.path.exists(os.path.dirname(result_save_target)):
                        shutil.rmtree(os.path.dirname(result_save_target))
                    os.makedirs(os.path.dirname(result_save_target))
                    XlsxWriterSave(result_save_target, zip(patch_path, result[-2], result[-1]))
                del method
        tn = sum([item[0] for item in results])
        fp = sum([item[1] for item in results])
        fn = sum([item[2] for item in results])
        tp = sum([item[3] for item in results])
        auc = sum([item[8] for item in results]) / range_num
        acc, prc, rc, f1 = calculate_metrics(tp, tn, fp, fn)
        print("-------------- Total performance of {} {}(s) ---------------".format(str(range_num), args.division_mode))
        print("TP:", tp)
        print("FP:", fp)
        print("TN:", tn)
        print("FN:", fn)
        print('Accuracy: %f -- Precision: %f -- Recall: %f -- F1: %f -- AUC: %f' % (acc, prc, rc, f1, auc))
        if args.save_detailed_result:
            patch_paths_all = [item for sublist in patch_paths for item in sublist]
            labels_all = [item for sublist in results for item in sublist[-2]]
            predictions_all = [item for sublist in results for item in sublist[-1]]
            result_all_save_target = os.path.join(save_base, "eval_result_all.xlsx")
            if os.path.exists(result_all_save_target):
                os.remove(result_all_save_target)
            XlsxWriterSave(result_all_save_target, zip(patch_paths_all, labels_all, predictions_all))


if __name__ == '__main__':
    main()
