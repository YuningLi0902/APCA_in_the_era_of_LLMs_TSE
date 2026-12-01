import os
import sys

from pathlib import Path

import xgboost as xgb

ROOT_DIR = Path(__file__).parent.parent.parent
sys.path.append(str(ROOT_DIR))
from util.EvalHelper import evl
from util.FileHelper import DumpPickleFile, LoadPickleFile


class ODSModel(object):
    def __init__(self, classifier_save_target, feature_path="default", train_data_file="default",
                 valid_data_file="default", test_data_file="default", dataset_for_string_key="default",
                 string_keys_output="string_keys.txt"):
        if os.path.exists(feature_path):
            self.feature_path = feature_path
        else:
            self.feature_path = "ODS_202_features_lin2022tosem.pkl"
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
        if os.path.isfile(dataset_for_string_key):
            self.dataset_for_string_key = dataset_for_string_key
        else:
            self.dataset_for_string_key = "../../datasets/Merge_all_patches.pkl"
        self.string_keys_output = string_keys_output
        self.classifier_save_target = classifier_save_target

        self.classifier = xgb.XGBClassifier(random_state=42, max_depth=6, gamma=0.5)

        self.string_features = ["S13_TYPE_OF_FAULTY_STATEMENT_AFTER_1", "S13_TYPE_OF_FAULTY_STATEMENT_AFTER_2",
                                "S13_TYPE_OF_FAULTY_STATEMENT_AFTER_3", "S13_TYPE_OF_FAULTY_STATEMENT_BEFORE_1",
                                "S13_TYPE_OF_FAULTY_STATEMENT_BEFORE_2", "S13_TYPE_OF_FAULTY_STATEMENT_BEFORE_3",
                                "S14_TYPE_OF_FAULTY_STATEMENT_PARENT", "S3_TYPE_OF_FAULTY_STATEMENT"]
        self.ods_features = None

        self.train_patches = None
        self.train_labels = None
        self.valid_patches = None
        self.valid_labels = None
        self.test_patches = None
        self.test_labels = None
        self.train_embeddings = None
        self.train_features = None
        self.valid_embeddings = None
        self.valid_features = None
        self.test_embeddings = None
        self.test_features = None

    def Save(self):
        DumpPickleFile(os.path.join(self.classifier_save_target, "xgb_model.pkl"), self.classifier)
        print("-------------- The classifier has been saved! --------------")

    def Load(self):
        file_list = os.listdir(self.classifier_save_target)
        model_file = None
        for item in file_list:
            if item == "xgb_model.pkl":
                model_file = item
                break
        if os.path.exists(self.classifier_save_target):
            self.classifier = LoadPickleFile(os.path.join(self.classifier_save_target, model_file))
        else:
            print("-------------- Fail to load target classifier! --------------")

    def PrepareStringKeys(self, overwrite=False):
        if os.path.exists(self.string_keys_output) and not overwrite:
            return
        self.ods_features = LoadPickleFile(self.feature_path)
        _, _, feature_all = self.LoadFormatData(self.dataset_for_string_key)
        string_set = set()
        for feature_list in feature_all:
            if len(feature_list) == 1 and feature_list[0] is None:
                continue
            CSFeatures = []
            for file_feature in feature_list:
                CSFeatures.append(file_feature[2][1])
            for j in range(len(CSFeatures)):
                item = CSFeatures[j]
                for i in range(len(item)):
                    if feature_list[j][2][0][i] in self.string_features:
                        if item[i] not in string_set:
                            string_set.add(item[i])
        string_set = sorted(list(string_set))
        with open(self.string_keys_output, "w") as f:
            f.write("\n".join(string_set))

    def GetEmbeddings(self, feature_all):
        if os.path.isfile(self.string_keys_output):
            with open(self.string_keys_output, 'r') as f:
                string_set = f.read().split("\n")
                string_set = sorted(string_set)
        else:
            string_set = []
        semi_features = []
        for feature_list in feature_all:
            if len(feature_list) == 1 and feature_list[0] is None:
                semi_features.append(None)
                continue
            CDFeatures = []
            RPFeatures = []
            CSFeatures = []
            for file_feature in feature_list:
                CDFeatures.append(file_feature[0][1])
                RPFeatures.append(file_feature[1][1])
                CSFeatures.append(file_feature[2][1])

            CD_vec = [eval(feature) if feature != '' else None for feature in CDFeatures[0]]
            for item in CDFeatures[1:]:
                for i in range(len(item)):
                    value = eval(item[i]) if item[i] != '' else None
                    if CD_vec[i] is None:
                        CD_vec[i] = value
                    elif value is not None:
                        CD_vec[i] += value

            RP_vec = [feature for feature in RPFeatures[0]]
            for item in RPFeatures[1:]:
                for i in range(len(item)):
                    RP_vec[i] += item[i]

            for j in range(len(CSFeatures)):
                item = CSFeatures[j]
                for i in range(len(item)):
                    if feature_list[j][2][0][i] in self.string_features:
                        if item[i] not in string_set:
                            string_set.append(item[i])
                    else:
                        if item[i] in ["true", "false"]:
                            item[i] = 1 if item[i] == "true" else 0
                        elif item[i] == '':
                            item[i] = None
                        else:
                            assert item[i] in ["true", "false", ""]

            semi_features.append([CD_vec, RP_vec, CSFeatures])

        vector_all = []
        string_set = sorted(string_set)
        for item in semi_features:
            if item is None:
                vector_all.append(None)
                continue
            CS_vec = []
            for feature in item[2][0]:
                if type(feature) == int or feature is None:
                    CS_vec.append(feature)
                else:
                    one_hot = [0] * len(string_set)
                    one_hot[string_set.index(feature)] = 1
                    CS_vec.append(one_hot)
            for f_feature in item[2][1:]:
                for i in range(len(f_feature)):
                    feature = f_feature[i]
                    if type(feature) == int:
                        if CS_vec[i] is None:
                            CS_vec[i] = feature
                        else:
                            CS_vec[i] = 1 if CS_vec[i] + feature > 0 else 0
                    elif feature is None:
                        pass
                    else:
                        one_hot = [0] * len(string_set)
                        one_hot[string_set.index(feature)] = 1
                        for j in range(len(CS_vec[i])):
                            CS_vec[i][j] = 1 if CS_vec[i][j] + one_hot[j] > 0 else 0
            feature_vector = []
            feature_vector.extend(item[0])
            feature_vector.extend(item[1])
            for feature in CS_vec:
                if type(feature) == list:
                    feature_vector.extend(feature)
                else:
                    feature_vector.append(feature)
            vector_all.append(feature_vector)
        with open(self.string_keys_output, "w") as f:
            f.write("\n".join(string_set))
        return vector_all

    def LoadFormatData(self, file_path):
        patch_prefix = "../"
        patches, labels = LoadPickleFile(file_path)
        patches_standard = []
        for path in patches:
            path_dirs = path[0].split('/')
            path_dirs[path_dirs.index("datasets") + 1] = "Merge"
            patches_standard.append('/'.join(path_dirs))
        features = [self.ods_features[patch_prefix + patch] for patch in patches_standard]
        return patches_standard, labels, features

    def PrepareData(self, train=True, test=True):
        self.ods_features = LoadPickleFile(self.feature_path)
        if train:
            self.train_patches, self.train_labels, self.train_features = self.LoadFormatData(self.train_data_file)
            self.valid_patches, self.valid_labels, self.valid_features = self.LoadFormatData(self.valid_data_file)
            print("Train Set:", len(self.train_labels))
            print("Valid Set:", len(self.valid_labels))
        if test:
            self.test_patches, self.test_labels, self.test_features = self.LoadFormatData(self.test_data_file)
            print("Test Set:", len(self.test_labels))

    def PrepareFeatures(self, train=True, test=True):
        if train:
            self.train_embeddings = self.GetEmbeddings(self.train_features)
            self.valid_embeddings = self.GetEmbeddings(self.valid_features)
        if test:
            self.test_embeddings = self.GetEmbeddings(self.test_features)
        self.EnsureValidSample()

    def EnsureValidSample(self):
        def _filter_split(prefix):
            emb_name = f"{prefix}_embeddings"
            feat_name = f"{prefix}_features"
            patch_name = f"{prefix}_patches"
            label_name = f"{prefix}_labels"

            embeddings = getattr(self, emb_name, None)
            # If this split wasn't prepared, skip
            if embeddings is None:
                return

            # Build keep indices where embedding exists
            keep_idx = [i for i, v in enumerate(embeddings) if v is not None]
            if len(keep_idx) == len(embeddings):
                return  # nothing to filter

            # Helper to apply filtering when the aligned list exists
            def _apply(name):
                lst = getattr(self, name, None)
                if lst is not None:
                    setattr(self, name, [lst[i] for i in keep_idx])

            _apply(emb_name)
            _apply(feat_name)
            _apply(patch_name)
            _apply(label_name)

        # Apply to each available split
        _filter_split('train')
        _filter_split('valid')
        _filter_split('test')

    def Train(self):
        print("-------------- start training ---------------")
        return self.classifier.fit(self.train_embeddings, self.train_labels,
                                   eval_set=[(self.valid_embeddings, self.valid_labels)])

    def RunTrainPipeline(self):
        self.PrepareData(test=False)
        self.PrepareFeatures(test=False)
        self.classifier = self.Train()
        self.Save()
        labels_pred = self.classifier.predict_proba(self.valid_embeddings)[:, 1]
        return evl(self.valid_labels, labels_pred, return_raw=True), self.valid_patches

    def RunTestPipeline(self):
        self.PrepareData(train=False)
        self.PrepareFeatures(train=False)
        self.Load()
        labels_pred = self.classifier.predict_proba(self.test_embeddings)[:, 1]
        return evl(self.test_labels, labels_pred, return_raw=True), self.test_patches
