import os
import sys

import torch
from pathlib import Path
from scipy.spatial import distance
from sklearn.linear_model import LogisticRegression
from transformers import AutoModel, AutoTokenizer

import numpy as np

ROOT_DIR = Path(__file__).parent.parent.parent
sys.path.append(str(ROOT_DIR))
from util.EvalHelper import evl
from util.FileHelper import DumpPickleFile, LoadPickleFile
from util.PatchHelper import ExtractPatchContentTian20Style


def GetFeatures(embeddings_1, embeddings_2):
    embeddings_1 = embeddings_1.cpu().numpy()
    embeddings_2 = embeddings_2.cpu().numpy()
    features = []
    for i in range(len(embeddings_1)):
        embedding1 = embeddings_1[i]
        embedding2 = embeddings_2[i]
        subtract = embedding1 - embedding2
        multiple = embedding1 * embedding2
        dot_product = np.dot(embedding1, embedding2)
        norm_1 = np.linalg.norm(embedding1)
        norm_2 = np.linalg.norm(embedding2)
        cosine = dot_product / (norm_1 * norm_2)
        euclidean = distance.euclidean(embedding1, embedding2)
        feature = np.hstack((subtract, multiple, cosine, euclidean))
        features.append(feature)
    return features


class Tian20Model(object):
    def __init__(self, classifier_save_target, model_path="default", train_data_file="default",
                 valid_data_file="default", test_data_file="default"):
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
        self.classifier_save_target = classifier_save_target

        self.use_cuda = True
        torch.cuda.empty_cache()
        self.model = AutoModel.from_pretrained(self.model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.device_ids = [0, 1]
        self.model = torch.nn.DataParallel(self.model, device_ids=self.device_ids)
        self.model.eval()

        self.classifier = LogisticRegression(solver='lbfgs', max_iter=1000, tol=0.2)

        self.max_length = 360
        self.batch_size = 128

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
        self.train_embeddings_1 = None
        self.train_embeddings_2 = None
        self.train_features = None
        self.valid_embeddings_1 = None
        self.valid_embeddings_2 = None
        self.valid_features = None
        self.test_embeddings_1 = None
        self.test_embeddings_2 = None
        self.test_features = None
        self.eval_labels = None
        self.eval_preds = None
        self.eval_paths = None

    def Save(self):
        DumpPickleFile(os.path.join(self.classifier_save_target, "lr_model.pkl"), self.classifier)
        print("-------------- The classifier has been saved! --------------")

    def Load(self):
        file_list = os.listdir(self.classifier_save_target)
        model_file = None
        for item in file_list:
            if item == "lr_model.pkl":
                model_file = item
                break
        if os.path.exists(self.classifier_save_target):
            self.classifier = LoadPickleFile(os.path.join(self.classifier_save_target, model_file))
        else:
            print("-------------- Fail to load target classifier! --------------")

    def GetEmbeddings(self, texts):
        embeddings_all = []
        i = 0
        while i * self.batch_size < len(texts):
            batched_text = texts[i * self.batch_size:(i + 1) * self.batch_size]
            with torch.no_grad():
                enc = self.tokenizer(batched_text, return_tensors='pt', truncation=True, padding=True,
                                     max_length=self.max_length)
                enc = {k: v.to(self.device) for k, v in enc.items()}
                out = self.model(**enc).last_hidden_state
                mask = enc['attention_mask'].unsqueeze(-1).type_as(out)
                emb = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                embeddings_all.append(emb)
                i += 1
        embeddings_all = torch.cat(embeddings_all, dim=0)
        return embeddings_all

    def PrepareData(self, train=True, test=True):
        def LoadFormatData(file_path):
            patches, labels = LoadPickleFile(file_path)
            patches = [path[0] for path in patches]
            texts_1, texts_2 = ExtractPatchContentTian20Style(patches)
            # texts_1 = [text.lower() for text in texts_1]  # only set when using bert-base-uncased
            # texts_2 = [text.lower() for text in texts_2]
            return patches, labels, texts_1, texts_2

        if train:
            self.train_patches, self.train_labels, self.train_texts_1, self.train_texts_2 = LoadFormatData(self.train_data_file)
            self.valid_patches, self.valid_labels, self.valid_texts_1, self.valid_texts_2 = LoadFormatData(self.valid_data_file)
            print("Train Set:", len(self.train_labels))
            print("Valid Set:", len(self.valid_labels))
        if test:
            self.test_patches, self.test_labels, self.test_texts_1, self.test_texts_2 = LoadFormatData(self.test_data_file)
            print("Test Set:", len(self.test_labels))

    def PrepareFeatures(self, train=True, test=True):
        if train:
            self.train_embeddings_1 = self.GetEmbeddings(self.train_texts_1)
            self.train_embeddings_2 = self.GetEmbeddings(self.train_texts_2)
            self.train_features = GetFeatures(self.train_embeddings_1, self.train_embeddings_2)
            self.valid_embeddings_1 = self.GetEmbeddings(self.valid_texts_1)
            self.valid_embeddings_2 = self.GetEmbeddings(self.valid_texts_2)
            self.valid_features = GetFeatures(self.valid_embeddings_1, self.valid_embeddings_2)
        if test:
            self.test_embeddings_1 = self.GetEmbeddings(self.test_texts_1)
            self.test_embeddings_2 = self.GetEmbeddings(self.test_texts_2)
            self.test_features = GetFeatures(self.test_embeddings_1, self.test_embeddings_2)

    def Train(self):
        print("-------------- start training ---------------")
        return self.classifier.fit(X=self.train_features, y=self.train_labels)

    def RunTrainPipeline(self):
        self.PrepareData(test=False)
        self.PrepareFeatures(test=False)
        self.classifier = self.Train()
        self.Save()
        labels_pred = self.classifier.predict_proba(self.valid_features)[:, 1]
        return evl(self.valid_labels, labels_pred, return_raw=True), self.valid_patches

    def RunTestPipeline(self):
        self.PrepareData(train=False)
        self.PrepareFeatures(train=False)
        self.Load()
        labels_pred = self.classifier.predict_proba(self.test_features)[:, 1]
        return evl(self.test_labels, labels_pred, return_raw=True), self.test_patches
