import gc
import logging
import os
import sys

from pathlib import Path
from sklearn import metrics

import numpy as np
from sklearn.metrics import accuracy_score, roc_curve, confusion_matrix, auc
from torch.utils.data import DataLoader
import torch.nn.functional as F

ROOT_DIR = Path(__file__).parent.parent.parent
sys.path.append(str(ROOT_DIR))
from util.FileHelper import LoadPickleFile
from baselines.CACHE.source.model.model import *
from baselines.CACHE.source.model.dataset_builder import DatasetBuilder
from baselines.CACHE.source.model.dataset_reader_binary import DatasetReader
from baselines.CACHE.Preprocessing.genOverfittingPatches import parse_info


def ConvertPatchName(source):
    if "correct" in source:
        path_prefix = "merge_patches_methods/correct"
    elif "overfitting" in source:
        path_prefix = "merge_patches_methods/overfitting"
    else:
        return None
    apr, tool, project, bug_id, patch_id = parse_info(source)
    method_out_path_prefix = path_prefix + '/methods' + '/' + tool + '/' + '_'.join(
        [tool, project, str(bug_id)]) + '/' + apr + '_' + str(patch_id)
    return method_out_path_prefix


def CalculateLoss(predictions, label, criterion):
    preds = F.log_softmax(predictions, dim=1)
    _, preds_label = torch.max(preds, dim=1)
    loss = criterion(preds, label)
    return loss


def ExactMatch(expected_labels, actual_labels):
    expected_labels = np.array(expected_labels, dtype=np.uint64)
    actual_labels = np.array(actual_labels, dtype=np.uint64)
    precision = metrics.precision_score(expected_labels, actual_labels)
    recall = metrics.recall_score(expected_labels, actual_labels)
    f1 = metrics.f1_score(expected_labels, actual_labels)
    accuracy = accuracy_score(expected_labels, actual_labels)
    return accuracy, precision, recall, f1


def LogResult(epoch, train_loss, test_loss, accuracy, precision, recall, f1, auc_):
    logging.info("epoch {0}".format(epoch))
    logging.info('{{"metric": "train_loss", "value": {0}}}'.format(train_loss))
    logging.info('{{"metric": "test_loss", "value": {0}}}'.format(test_loss))
    logging.info('{{"metric": "accuracy", "value": {0}}}'.format(accuracy))
    logging.info('{{"metric": "precision", "value": {0}}}'.format(precision))
    logging.info('{{"metric": "recall", "value": {0}}}'.format(recall))
    logging.info('{{"metric": "f1", "value": {0}}}'.format(f1))
    logging.info('{{"metric": "auc", "value": {0}}}'.format(auc_))


class CACHEModel(object):
    def __init__(self, model_save_target, dataset_path="default", train_data_file="default", valid_data_file="default",
                 test_data_file="default"):
        if os.path.isfile(train_data_file):
            self.train_data_file = train_data_file
        else:
            self.train_data_file = "../../datasets/patch_path_train_group_0.pkl"
        if os.path.exists(dataset_path):
            self.dataset_path = dataset_path
        else:
            self.dataset_path = "Preprocessing/ast_path/java"
        if os.path.isfile(valid_data_file):
            self.valid_data_file = valid_data_file
        else:
            self.valid_data_file = "../../datasets/patch_path_test_group_0.pkl"
        if os.path.isfile(test_data_file):
            self.test_data_file = test_data_file
        else:
            self.test_data_file = "../../datasets/patch_path_test_group_0.pkl"
        self.model_save_target = model_save_target

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.max_path_length = 100
        self.max_context_length = 160

        self.max_epoch = 40
        self.terminal_embed_size = 128
        self.path_embed_size = 128
        self.encode_size = 160
        self.path_rnn_size = 128
        self.weight_size = 256
        self.hidden_size = 256
        self.rnn_dropout = 0.6
        self.dropout_prob = 0.46
        self.batch_size = 64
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
        self.train_patches = None
        self.train_labels = None
        self.valid_patches = None
        self.valid_labels = None
        self.test_patches = None
        self.test_labels = None
        self.best_epoch = -1
        self.max_f1 = 0
        self.max_tn = 0
        self.max_fp = 0
        self.max_fn = 0
        self.max_tp = 0
        self.max_acc = 0
        self.max_prc = 0
        self.max_rc = 0
        self.max_auc_ = 0
        self.eval_labels = None
        self.eval_preds = None
        self.eval_paths = None
        self.c2p_reflection = {}

        self.criterion = nn.NLLLoss(weight=1 / torch.tensor([1] * 2, dtype=torch.float32).to(self.device)).to(
            self.device)
        self.learning_rate = 0.0003
        self.beta_min = 0.9
        self.beta_max = 0.999
        self.weight_decay = 1.31e-3

        self.InitReader()

        self.model = binaryClassifier(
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
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate,
                                          betas=(self.beta_min, self.beta_max),
                                          weight_decay=self.weight_decay)
        gc.collect()

    def Save(self):
        for checkpoint in os.listdir(self.model_save_target):
            if checkpoint.startswith("checkpoint"):
                os.remove(os.path.join(self.model_save_target, checkpoint))
        torch.save(self.model.state_dict(), os.path.join(self.model_save_target, 'checkpoint' + str(self.best_epoch)))
        print("-------------- The model has been saved! --------------")

    def Load(self):
        file_list = os.listdir(self.model_save_target)
        concrete_cp = None
        for item in file_list:
            if item.startswith("checkpoint"):
                concrete_cp = item
                break
        checkpoint = torch.load(os.path.join(self.model_save_target, concrete_cp))
        self.model.load_state_dict(checkpoint)
        print("-------------- Load target model parameter successfully! --------------")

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

    def PrepareData(self, train=True, test=True):
        def LoadFormatData(file_path):
            patches, labels = LoadPickleFile(file_path)
            c2p_name_dict = {}
            patch_paths = []
            for path in patches:
                patch_path = path[0]
                cache_name = ConvertPatchName(patch_path)
                patch_paths.append(cache_name)
                c2p_name_dict.update({cache_name: patch_path})
            return patch_paths, labels, c2p_name_dict

        if train:
            self.train_patches, self.train_labels, c2p_name_dict_train = LoadFormatData(self.train_data_file)
            self.valid_patches, self.valid_labels, c2p_name_dict_valid = LoadFormatData(self.valid_data_file)
            self.c2p_reflection.update(c2p_name_dict_train)
            self.c2p_reflection.update(c2p_name_dict_valid)
            print("Train Set:", len(self.train_labels))
            print("Valid Set:", len(self.valid_labels))
            self.builder = DatasetBuilder(self.reader, self, self.train_patches, self.valid_patches, self.c2p_reflection)
            self.builder.init_train_dataset()
            self.builder.init_test_dataset()
            if self.shuffle_variable_indexes:
                self.builder.refresh_train_dataset()
        if test:
            self.train_patches, self.train_labels, c2p_name_dict_train = LoadFormatData(self.train_data_file)
            self.test_patches, self.test_labels, c2p_name_dict_test = LoadFormatData(self.test_data_file)
            self.c2p_reflection.update(c2p_name_dict_train)
            self.c2p_reflection.update(c2p_name_dict_test)
            print("Test Set:", len(self.test_labels))
            self.builder = DatasetBuilder(self.reader, self, self.train_patches, self.test_patches, self.c2p_reflection)
            self.builder.init_test_dataset()
            if self.shuffle_variable_indexes:
                self.builder.refresh_train_dataset()

    def Evaluate(self, data_loader):
        self.model.eval()
        with torch.no_grad():
            test_loss = 0.0
            expected_labels = []
            actual_labels = []
            acutal_locations = []
            allStarts = []
            patch_paths = []
            for i_batch, sample_batched in enumerate(data_loader):
                starts = sample_batched['starts'].to(self.device)
                paths = sample_batched['paths'].to(self.device)
                ends = sample_batched['ends'].to(self.device)
                label = sample_batched['label'].to(self.device)
                paths_length = sample_batched['paths_length'].to(self.device)
                locations = sample_batched['locations'].to(self.device)
                patch_path = sample_batched['patch_path']
                acutal_locations.extend(locations)
                expected_labels.extend(label.cpu())
                patch_paths.extend(patch_path)
                preds = self.model.forward(starts, paths, ends, paths_length)
                loss = CalculateLoss(preds, label, self.criterion)
                test_loss += loss.item()
                _, preds_label = torch.max(F.log_softmax(preds, dim=1), dim=1)
                actual_labels.extend(preds_label.cpu())
                allStarts.extend(starts)

            expected_labels = np.array(expected_labels)
            actual_labels = np.array(actual_labels)
            accuracy, precision, recall, f1 = ExactMatch(expected_labels, actual_labels)
            fpr, tpr, thresholds = roc_curve(y_true=expected_labels, y_score=actual_labels, pos_label=1)
            auc_ = auc(fpr, tpr)
            tn, fp, fn, tp = confusion_matrix(expected_labels, actual_labels).ravel()
            print("TP:", tp)
            print("FP:", fp)
            print("TN:", tn)
            print("FN:", fn)
            return test_loss, accuracy, precision, recall, f1, auc_, tn, fp, fn, tp, expected_labels, actual_labels, patch_paths

    def Train(self):
        for epoch in range(self.max_epoch):
            train_loss = 0.0
            train_data_loader = DataLoader(self.builder.train_dataset, batch_size=self.batch_size, shuffle=True)
            if self.shuffle_variable_indexes:
                self.builder.refresh_train_dataset()
            self.model.train()
            for i_batch, sample_batched in enumerate(train_data_loader):
                starts = sample_batched['starts'].to(self.device)
                paths = sample_batched['paths'].to(self.device)
                ends = sample_batched['ends'].to(self.device)
                label = sample_batched['label'].to(self.device)
                paths_length = sample_batched['paths_length'].to(self.device)
                ids = sample_batched['id'].to(self.device)
                self.optimizer.zero_grad()
                preds = self.model.forward(starts, paths, ends, paths_length)
                _, preds_label = torch.max(preds, dim=1)
                loss = CalculateLoss(preds, label, self.criterion)
                loss.backward()
                self.optimizer.step()
                train_loss += loss.item()
            if self.shuffle_variable_indexes:
                self.builder.refresh_test_dataset()
            test_data_loader = DataLoader(self.builder.test_dataset, batch_size=self.batch_size, shuffle=False)
            test_loss, top1_accuracy, precision, recall, f1, auc_, tn, fp, fn, tp, y_true, y_score, patch_paths = self.Evaluate(
                test_data_loader)
            LogResult(epoch, train_loss, test_loss, top1_accuracy, precision, recall, f1, auc_)
            if f1 > self.max_f1:
                self.max_tn = tn
                self.max_fp = fp
                self.max_fn = fn
                self.max_tp = tp
                self.max_acc = top1_accuracy
                self.max_prc = precision
                self.max_rc = recall
                self.max_f1 = f1
                self.max_auc_ = auc_
                self.eval_labels = y_true
                self.eval_preds = [1 if score >= 0.5 else 0 for score in y_score]
                self.eval_paths = patch_paths
                self.best_epoch = epoch
                self.Save()

    def Test(self):
        self.model.eval()
        with torch.no_grad():
            expected_labels = []
            actual_labels = []
            data_loader = DataLoader(self.builder.test_dataset, batch_size=self.batch_size, shuffle=True)
            patch_paths = []
            for sample_batched in data_loader:
                starts = sample_batched['starts'].to(self.device)
                paths = sample_batched['paths'].to(self.device)
                ends = sample_batched['ends'].to(self.device)
                label = sample_batched['label'].to(self.device)
                paths_length = sample_batched['paths_length'].to(self.device)
                patch_path = sample_batched['patch_path']
                expected_labels.extend(label.cpu())
                patch_paths.extend(patch_path)
                preds = self.model.forward(starts, paths, ends, paths_length)
                preds = F.log_softmax(preds, dim=1)
                _, preds_label = torch.max(preds, dim=1)
                actual_labels.extend(preds_label.cpu())

            expected_labels = np.array(expected_labels)
            actual_labels = np.array(actual_labels)
            accuracy, precision, recall, f1 = ExactMatch(expected_labels, actual_labels)
            fpr, tpr, thresholds = roc_curve(y_true=expected_labels, y_score=actual_labels, pos_label=1)
            auc_ = auc(fpr, tpr)
        tn, fp, fn, tp = confusion_matrix(expected_labels, actual_labels).ravel()
        print("TP:", tp)
        print("FP:", fp)
        print("TN:", tn)
        print("FN:", fn)
        print('Accuracy: %f -- Precision: %f -- Recall: %f -- F1: %f -- AUC: %f' % (
            accuracy, precision, recall, f1, auc_))
        return (tn, fp, fn, tp, accuracy, precision, recall, f1, auc_, expected_labels,
                [1 if score >= 0.5 else 0 for score in actual_labels]), patch_paths

    def ReturnBestPerformance(self):
        return (self.max_tn, self.max_fp, self.max_fn, self.max_tp, self.max_acc, self.max_prc, self.max_rc,
                self.max_f1, self.max_auc_, self.eval_labels, self.eval_preds), self.eval_paths

    def RunTrainPipeline(self):
        self.PrepareData(test=False)
        self.Train()
        return self.ReturnBestPerformance()

    def RunTestPipeline(self):
        self.PrepareData(train=False)
        self.Load()
        return self.Test()
