import os
import sys

from pathlib import Path

from scipy.spatial import distance
from sklearn.metrics.pairwise import paired_cosine_distances
from transformers import AutoModel, AutoTokenizer

import xgboost as xgb
import numpy as np

try:
    import torch
except Exception:
    torch = None

ROOT_DIR = Path(__file__).parent.parent.parent
sys.path.append(str(ROOT_DIR))
from util.EvalHelper import evl
from util.FileHelper import DumpPickleFile, LoadPickleFile, LoadJsonFile
from util.PatchHelper import ExtractPatchContentAPPTStyle, ExtractPatchInfo


def Subtraction(buggy, patched):
    return patched - buggy


def Multiplication(buggy, patched):
    return buggy * patched


def CosineSimilarity(buggy, patched):
    return paired_cosine_distances(buggy, patched)


def EuclideanSimilarity(buggy, patched):
    return distance.euclidean(buggy, patched)


def MultiDiffFeatures(buggy, patched):
    subtract = Subtraction(buggy, patched)
    multiple = Multiplication(buggy, patched)
    dot_product = np.dot(buggy, patched)
    norm_1 = np.linalg.norm(buggy)
    norm_2 = np.linalg.norm(patched)
    cos = dot_product / (norm_1 * norm_2)
    euc = EuclideanSimilarity(buggy, patched)

    return subtract, multiple, cos, euc


def PrepareEngineeringFeatures(engineering_features):
    split_index = 182  # 156 + 26
    features = []
    for item in engineering_features:
        if len(item) == 1:
            features.append(np.array(item[0]))
        else:
            zipped_feature = [None] * 195
            for file_feature in item:
                for i in range(len(file_feature)):
                    element = file_feature[i]
                    if i < split_index:
                        if type(element) == int:
                            if zipped_feature[i] is None:
                                zipped_feature[i] = element
                            else:
                                zipped_feature[i] += element
                    else:
                        if type(element) == int:
                            if zipped_feature[i] is None:
                                zipped_feature[i] = element
                            else:
                                zipped_feature[i] = zipped_feature[i] or element
            features.append(np.array(zipped_feature))
    return features


class PANTHERModel(object):
    def __init__(self, classifier_save_target, ods_json_root="default", model_path="default", train_data_file="default",
                 valid_data_file="default", test_data_file="default", dataset_name="Lin2022TOSEM"):
        if os.path.exists(ods_json_root):
            self.ods_json_root = ods_json_root
        else:
            self.ods_json_root = "../ODS/ODS_features_lin2022tosem"
        if os.path.exists(model_path):
            self.model_path = model_path
        else:
            self.model_path = "../../../../downloads/models/models--bert-large-cased"
        if os.path.isfile(train_data_file):
            self.train_data_file = train_data_file
        else:
            self.train_data_file = "../../datasets/patch_path_train_group_0.pkl"
        if os.path.isfile(valid_data_file):
            self.valid_data_file = valid_data_file
        else:
            self.valid_data_file = "../../datasets/patch_path_test_group_0.pkl"
        if os.path.isfile(test_data_file):
            self.test_data_file = test_data_file
        else:
            self.test_data_file = "../../datasets/patch_path_test_group_0.pkl"
        self.dataset_name = dataset_name
        self.classifier_save_target = classifier_save_target

        self.classifier_dl = None
        self.classifier_ef = None

        torch.cuda.empty_cache()
        self.model = AutoModel.from_pretrained(self.model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.device_ids = [0, 1]
        self.model = torch.nn.DataParallel(self.model, device_ids=self.device_ids)
        self.model.eval()

        self.batch_size = 16
        self.max_length = 360

        self.train_patches = None
        self.train_labels = None
        self.train_texts_1 = None
        self.train_texts_2 = None
        self.valid_patches = None
        self.valid_labels = None
        self.valid_texts_1 = None
        self.valid_texts_2 = None
        self.test_patches = None
        self.test_labels = None
        self.test_texts_1 = None
        self.test_texts_2 = None
        self.train_features = None
        self.valid_features = None
        self.test_features = None

        self.train_embeddings_dl = None
        self.valid_embeddings_dl = None
        self.test_embeddings_dl = None
        self.train_embeddings_ef = None
        self.valid_embeddings_ef = None
        self.test_embeddings_ef = None

        self.not_in_set = set()

    def Save(self):
        DumpPickleFile(os.path.join(self.classifier_save_target, "xgb_models.pkl"),
                       (self.classifier_dl, self.classifier_ef))
        print("-------------- The classifiers has been saved! --------------")

    def Load(self):
        file_list = os.listdir(self.classifier_save_target)
        model_file = None
        for item in file_list:
            if item == "xgb_models.pkl":
                model_file = item
                break
        if os.path.exists(self.classifier_save_target):
            self.classifier_dl, self.classifier_ef = LoadPickleFile(os.path.join(self.classifier_save_target,
                                                                                 model_file))
        else:
            print("-------------- Fail to load target classifiers! --------------")

    def ExtractTargetEngineeringFeatures(self, patch_path):
        def NameReflect(dataset_path):
            correctness, proj, bug_id, tool, patch_id = ExtractPatchInfo(dataset_path, self.dataset_name, True)
            correctness = "correct" if correctness == 1 else "overfitting"
            related_json_directory = "/".join(
                [self.ods_json_root, correctness, "_".join([tool, str(patch_id)]), proj])
            json_file_prefix = "_".join([proj, str(bug_id), tool, str(patch_id)])
            target_json_files = []
            for item in os.listdir(related_json_directory):
                if item.startswith(json_file_prefix):
                    target_json_files.append(os.path.join(related_json_directory, item))
            return target_json_files

        RP2_candidate = ["S10_METHOD_CALL_WITH_NULL_GUARD", "S12_METHOD_CALL_WITH_TRY_CATCH",
                         "S16_HAS_Invocations_Prone_Exception", "S18_In_Synchronized_Method",
                         "S1_LOCAL_VAR_NOT_ASSIGNED", "S1_LOCAL_VAR_NOT_USED",
                         "S2_SIMILAR_OBJECT_TYPE_WITH_NORMAL_GUARD", "S2_SIMILAR_OBJECT_TYPE_WITH_NULL_GUARD",
                         "S5_SIMILAR_PRIMITIVE_TYPE_WITH_NORMAL_GUARD", "S5_SIMILAR_PRIMITIVE_TYPE_WITH_NULL_GUARD",
                         "S7_OBJECT_USED_IN_ASSIGNMENT", "S8_PRIMITIVE_USED_IN_ASSIGNMENT",
                         "S9_METHOD_CALL_WITH_NORMAL_GUARD"]
        RP2_complete = ['S10_METHOD_CALL_WITH_NULL_GUARD', 'S11_FAULTY_CLASS_EXCEPTION_TYPE',
                        'S12_METHOD_CALL_WITH_TRY_CATCH', 'S15_HAS_OBJECTIVE_METHOD_CALL',
                        'S16_HAS_Invocations_Prone_Exception', 'S18_In_Synchronized_Method',
                        'S1_LOCAL_VAR_NOT_ASSIGNED', 'S1_LOCAL_VAR_NOT_USED',
                        'S2_SIMILAR_OBJECT_TYPE_WITH_NORMAL_GUARD', 'S2_SIMILAR_OBJECT_TYPE_WITH_NULL_GUARD',
                        'S4_Field_NOT_ASSIGNED', 'S4_Field_NOT_USED', 'S5_SIMILAR_PRIMITIVE_TYPE_WITH_NORMAL_GUARD',
                        'S5_SIMILAR_PRIMITIVE_TYPE_WITH_NULL_GUARD', 'S6_METHOD_THROWS_EXCEPTION',
                        'S7_OBJECT_USED_IN_ASSIGNMENT', 'S8_PRIMITIVE_USED_IN_ASSIGNMENT',
                        'S9_METHOD_CALL_WITH_NORMAL_GUARD']
        ods_feature_files = NameReflect(patch_path)
        ods_features = []

        for file in ods_feature_files:
            try:
                P4J_vector = []
                repair_patterns = []
                repair_patterns2 = []

                feature_json = LoadJsonFile(file)
                features_list = feature_json["files"][0]["features"]
                P4J = features_list[-2]  # -3
                RP = features_list[-1]  # -2
                RP2 = features_list[-3]  # -1

                for item in RP2_complete:
                    if item not in RP2:
                        self.not_in_set.add(item)

                for k, v in list(P4J.values())[0].items():
                    P4J_vector.append(int(v))

                for k, v in RP["repairPatterns"].items():
                    repair_patterns.append(v)

                for k, v in RP2.items():
                    if k in RP2_candidate:
                        assert v in ["true", "false"]
                        repair_patterns2.append(1 if v == "true" else 0)

                if len(P4J_vector) != 156 or len(repair_patterns) != 26 or len(repair_patterns2) != 13:
                    if len(P4J_vector) == 0:
                        P4J_vector = [None] * 156
                        ods_features.append(P4J_vector + repair_patterns + repair_patterns2)
                    else:
                        print("name: {}, exception: {}".format(patch_path, "null feature or shape error"))
                        ods_features.append([])
                else:
                    ods_features.append(P4J_vector + repair_patterns + repair_patterns2)
            except Exception as e:
                print("name: {}, exception: {}".format(patch_path, e))
                ods_features.append([])
        return ods_features

    def PrepareData(self, train=True, test=True):
        def LoadFormatData(file_path):
            patches, labels = LoadPickleFile(file_path)
            patches = [path[0] for path in patches]
            ods_features = [self.ExtractTargetEngineeringFeatures(patch) for patch in patches]
            texts_1, texts_2 = ExtractPatchContentAPPTStyle(patches)
            return patches, labels, ods_features, texts_1, texts_2

        if train:
            self.train_patches, self.train_labels, self.train_features, self.train_texts_1, self.train_texts_2 = LoadFormatData(
                self.train_data_file)
            self.valid_patches, self.valid_labels, self.valid_features, self.valid_texts_1, self.valid_texts_2 = LoadFormatData(
                self.valid_data_file)
            print("Train Set:", len(self.train_labels))
            print("Valid Set:", len(self.valid_labels))
        if test:
            self.test_patches, self.test_labels, self.test_features, self.test_texts_1, self.test_texts_2 = LoadFormatData(
                self.test_data_file)
            print("Test Set:", len(self.test_labels))

    def PrepareDeepLearningFeatures(self, buggy_text, patched_text):
        embeddings_all_b = []
        embeddings_all_p = []
        i = 0
        while i * self.batch_size < len(buggy_text):
            batched_buggy_text = buggy_text[i * self.batch_size:(i + 1) * self.batch_size]
            batched_patched_text = patched_text[i * self.batch_size:(i + 1) * self.batch_size]
            with torch.no_grad():
                enc_b = self.tokenizer(batched_buggy_text, return_tensors='pt', truncation=True, padding=True,
                                       max_length=self.max_length)
                enc_p = self.tokenizer(batched_patched_text, return_tensors='pt', truncation=True, padding=True,
                                       max_length=self.max_length)

                enc_b = {k: v.to(self.device) for k, v in enc_b.items()}
                enc_p = {k: v.to(self.device) for k, v in enc_p.items()}

                out_b = self.model(**enc_b).last_hidden_state  # [N, L, H]
                out_p = self.model(**enc_p).last_hidden_state  # [N, L, H]

                mask_b = enc_b['attention_mask'].unsqueeze(-1).type_as(out_b)  # [N, L, 1]
                mask_p = enc_p['attention_mask'].unsqueeze(-1).type_as(out_p)  # [N, L, 1]

                emb_b = (out_b * mask_b).sum(dim=1) / mask_b.sum(dim=1).clamp(min=1e-9)  # [N, H]
                emb_p = (out_p * mask_p).sum(dim=1) / mask_p.sum(dim=1).clamp(min=1e-9)  # [N, H]

                embeddings_all_b.append(emb_b)
                embeddings_all_p.append(emb_p)
                i += 1

        embeddings_all_b = torch.cat(embeddings_all_b, dim=0)
        embeddings_all_p = torch.cat(embeddings_all_p, dim=0)

        embeddings_all_b = embeddings_all_b.cpu().numpy()
        embeddings_all_p = embeddings_all_p.cpu().numpy()

        features = []
        for i in range(len(embeddings_all_p)):
            ebb = embeddings_all_b[i]
            ebp = embeddings_all_p[i]
            subtract, multiple, cos, euc = MultiDiffFeatures(ebb, ebp)
            feature = np.hstack((subtract, multiple, cos, euc,)).flatten()
            features.append(feature)
        return features

    def EnsureValidSample(self):
        def _filter_split(prefix):
            text_1_name = f"{prefix}_texts_1"
            text_2_name = f"{prefix}_texts_2"
            feat_name = f"{prefix}_features"
            patch_name = f"{prefix}_patches"
            label_name = f"{prefix}_labels"

            features = getattr(self, feat_name, None)
            # If this split wasn't prepared, skip
            if not features:
                return

            # Build keep indices where embedding exists
            keep_idx = [i for i, v in enumerate(features) if v[0]]
            if len(keep_idx) == len(features):
                return  # nothing to filter

            # Helper to apply filtering when the aligned list exists
            def _apply(name):
                lst = getattr(self, name, None)
                if lst is not None:
                    setattr(self, name, [lst[i] for i in keep_idx])

            _apply(text_1_name)
            _apply(text_2_name)
            _apply(feat_name)
            _apply(patch_name)
            _apply(label_name)

        # Apply to each available split
        _filter_split('train')
        _filter_split('valid')
        _filter_split('test')

    def PrepareFeatures(self, train=True, test=True):
        self.EnsureValidSample()
        if train:
            self.train_embeddings_dl = self.PrepareDeepLearningFeatures(self.train_texts_1, self.train_texts_2)
            self.valid_embeddings_dl = self.PrepareDeepLearningFeatures(self.valid_texts_1, self.valid_texts_2)
            self.train_embeddings_ef = PrepareEngineeringFeatures(self.train_features)
            self.valid_embeddings_ef = PrepareEngineeringFeatures(self.valid_features)
        if test:
            self.test_embeddings_dl = self.PrepareDeepLearningFeatures(self.test_texts_1, self.test_texts_2)
            self.test_embeddings_ef = PrepareEngineeringFeatures(self.test_features)

    def Train(self):
        print("-------------- start training ---------------")
        xgb_params = {'objective': 'binary:logistic', 'verbosity': 0, }
        dtrain_dl = xgb.DMatrix(self.train_embeddings_dl, label=self.train_labels)
        dtrain_ef = xgb.DMatrix(self.train_embeddings_ef, label=self.train_labels)
        self.classifier_dl = xgb.train(params=xgb_params, dtrain=dtrain_dl, num_boost_round=100)
        self.classifier_ef = xgb.train(params=xgb_params, dtrain=dtrain_ef, num_boost_round=100)

    def Evaluate(self, train=True):
        if train:
            embeddings_dl = self.valid_embeddings_dl
            embeddings_ef = self.valid_embeddings_ef
            labels = self.valid_labels
            patches = self.valid_patches
        else:
            embeddings_dl = self.test_embeddings_dl
            embeddings_ef = self.test_embeddings_ef
            labels = self.test_labels
            patches = self.test_patches
        d_dl = xgb.DMatrix(embeddings_dl, label=labels)
        d_ef = xgb.DMatrix(embeddings_ef, label=labels)
        y_pred_dl = self.classifier_dl.predict(d_dl)
        y_pred_ef = self.classifier_ef.predict(d_ef)
        y_pred_c = y_pred_dl * 0.5 + y_pred_ef * 0.5
        return evl(labels, y_pred_c, return_raw=True), patches

    def RunTrainPipeline(self):
        self.PrepareData(test=False)
        self.PrepareFeatures(test=False)
        self.Train()
        self.Save()
        return self.Evaluate()

    def RunTestPipeline(self):
        self.PrepareData(train=False)
        self.PrepareFeatures(train=False)
        self.Load()
        return self.Evaluate(train=False)
