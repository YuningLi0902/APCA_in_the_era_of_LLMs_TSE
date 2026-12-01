import os
import sys

from pathlib import Path
from scipy.spatial import distance
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

import numpy as np
import xgboost as xgb

ROOT_DIR = Path(__file__).parent.parent.parent
sys.path.append(str(ROOT_DIR))
from util.EvalHelper import evl
from util.FileHelper import DumpPickleFile, LoadPickleFile, ReadFileContent
from baselines.RLSA.source.model.model import *
from baselines.RLSA.source.model.dataset_builder import DatasetBuilder
from baselines.RLSA.source.model.dataset_reader_binary import DatasetReader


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


class RLSAModel(object):
    def __init__(self, classifier_save_target, slice_text_path="default", dataset_path="default", model_path="default",
                 train_data_file="default", valid_data_file="default", test_data_file="default",
                 dataset_name="Lin2022TOSEM"):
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
        self.dataset_name = dataset_name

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

        self.classifier = None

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

        self.c2p_reflection = {}

    def Save(self):
        DumpPickleFile(os.path.join(self.classifier_save_target, "xgb_models.pkl"), self.classifier)
        print("-------------- The classifier has been saved! --------------")

    def Load(self):
        file_list = os.listdir(self.classifier_save_target)
        model_file = None
        for item in file_list:
            if item == "xgb_models.pkl":
                model_file = item
                break
        if os.path.exists(self.classifier_save_target):
            self.classifier = LoadPickleFile(os.path.join(self.classifier_save_target, model_file))
        else:
            print("-------------- Fail to load target classifier! --------------")

    def LoadCACHEModel(self):
        inner_path = self.classifier_save_target.split('/')
        inner_path[inner_path.index("RLSA")] = "CACHE"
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
                self.train_data_file)
            self.test_patches, self.test_patches_ast, self.test_labels, c2p_name_dict_test = LoadFormatData(
                self.test_data_file)
            self.c2p_reflection.update(c2p_name_dict_train)
            self.c2p_reflection.update(c2p_name_dict_test)
            print("Test Set:", len(self.test_labels))
            self.test_patched_text, self.test_buggy_text = self.PrepareTextInput(self.test_patches)
            self.builder = DatasetBuilder(self.reader, self, self.train_patches_ast, self.test_patches_ast,
                                          self.c2p_reflection, shuffle=False)
            self.builder.init_test_dataset()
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

    def Train(self):
        print("-------------- start training ---------------")
        xgb_params = {'objective': 'binary:logistic', 'verbosity': 0, }
        dtrain = xgb.DMatrix(self.train_combine_embeddings, label=self.train_labels)
        self.classifier = xgb.train(params=xgb_params, dtrain=dtrain, num_boost_round=100)

    def Evaluate(self, train=True):
        if train:
            embeddings = self.valid_combine_embeddings
            labels = self.valid_labels
            patches = [path[0] for path in self.valid_patches]
        else:
            embeddings = self.test_combine_embeddings
            labels = self.test_labels
            patches = [path[0] for path in self.test_patches]
        d = xgb.DMatrix(embeddings, label=labels)
        y_pred = self.classifier.predict(d)
        return evl(labels, y_pred, return_raw=True), patches

    def RunTrainPipeline(self):
        self.PrepareData(test=False)
        self.LoadCACHEModel()
        self.GetEmbeddings(test=False)
        self.Train()
        self.Save()
        return self.Evaluate()

    def RunTestPipeline(self):
        self.PrepareData(train=False)
        self.LoadCACHEModel()
        self.GetEmbeddings(train=False)
        self.Load()
        return self.Evaluate(train=False)
