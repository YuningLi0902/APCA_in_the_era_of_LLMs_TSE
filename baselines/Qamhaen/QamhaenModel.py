import os
import sys

import random

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from pathlib import Path
from transformers import AutoModel, AutoTokenizer

import numpy as np
from sklearn.preprocessing import StandardScaler

from keras.layers.wrappers import Bidirectional
from keras.models import Sequential
import tensorflow as tf
from tensorflow import keras
from keras import backend as K
from keras import models
from keras.layers import MaxPool1D, Activation, Dense, Flatten, Input, Multiply, Permute, RepeatVector, Reshape, \
    Concatenate, Conv1D, LSTM, Dot
from keras import layers

ROOT_DIR = Path(__file__).parent.parent.parent
sys.path.append(str(ROOT_DIR))
from util.EvalHelper import evl
from util.FileHelper import LoadPickleFile, LoadJson
from util.PatchHelper import ExtractPatchInfo


class TransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.5):
        super().__init__()
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = keras.Sequential(
            [layers.Dense(ff_dim, activation="relu"), layers.Dense(embed_dim),]
        )
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(rate)
        self.dropout2 = layers.Dropout(rate)

    def call(self, inputs, training):
        attn_output = self.att(inputs, inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)


def GetQAAttentionTensor(dimension_bug_report, dimension_commit_message):
    embed_dim = 16  # Embedding size for each token
    num_heads = 4  # Number of attention heads
    ff_dim = 16  # Hidden layer size in feed forward network inside transformer
    # inputs = layers.Input(shape=(maxlen,))
    transformer_block = TransformerBlock(embed_dim, num_heads, ff_dim)
    # x = transformer_block(x)

    seq_maxlen = dimension_bug_report[0]
    QA_EMBED_SIZE = dimension_bug_report[1]
    inputs_1 = layers.Input(shape=dimension_bug_report)
    out_1 = transformer_block(inputs_1)

    # answer
    inputs_2 = layers.Input(shape=dimension_commit_message)
    out_2 = transformer_block(inputs_2)

    attOut = Dot(axes=2, normalize=True)([out_1, out_2])
    attOut = Flatten()(attOut)  # shape is now only (samples,)
    attOut = Dense((64 * (dimension_bug_report[1])))(attOut)
    attOut = Reshape((64, dimension_bug_report[1]))(attOut)

    flatAttOut = Flatten()(attOut)
    flatQencOut = Flatten()(out_1)

    similarity = Dot(axes=1, normalize=True)([flatQencOut, flatAttOut])

    output_tensor = Dense(1, activation='sigmoid')(similarity)

    model = models.Model([inputs_1, inputs_2], output_tensor)

    model.compile(loss='binary_crossentropy', optimizer=tf.keras.optimizers.Adam(learning_rate=0.005), metrics=['AUC'])

    return model


class QamhaenModel(object):
    def __init__(self, qa_model_save_path, bug_report_path="default", message_path="default", model_path="default",
                 train_data_file="default", valid_data_file="default", test_data_file="default",
                 dataset_name="Lin2022TOSEM"):
        if os.path.isfile(bug_report_path):
            self.bug_report_path = bug_report_path
        else:
            self.bug_report_path = "clean_d4j12_bug_report.json"
        if os.path.isfile(message_path):
            self.message_path = message_path
        else:
            self.message_path = "patch_message_lin2022tosem.pkl"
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
        self.qa_model_save_path = qa_model_save_path

        self.classifier_dl = None
        self.classifier_ef = None

        torch.cuda.empty_cache()
        self.model = None
        self.embedding_model = AutoModel.from_pretrained(self.model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.embedding_model.to(self.device)
        self.device_ids = [0, 1]
        self.embedding_model = torch.nn.DataParallel(self.embedding_model, device_ids=self.device_ids)
        self.embedding_model.eval()

        self.embedding_batch_size = 64
        self.embedding_max_length = 512
        self.train_batch_size = 128
        self.optimizer_lr = 5e-3
        self.threshold = 0.5
        self.patience = 1
        self.max_epochs = 10
        self.auc_delta = 1e-6
        self.seq_maxlen = 64
        self.part_dim = -1
        self.best_epoch = -1
        self.max_tn = 0
        self.max_fp = 0
        self.max_fn = 0
        self.max_tp = 0
        self.max_acc = 0
        self.max_prc = 0
        self.max_rc = 0
        self.max_f1 = 0
        self.max_auc_ = 0

        self.bug_report = None
        self.commit_message = None

        self.scaler = None

        self.train_patches = None
        self.train_labels = None
        self.valid_patches = None
        self.valid_labels = None
        self.test_patches = None
        self.test_labels = None

        self.standard_train_samples = None
        self.standard_train_labels = None
        self.standard_valid_samples = None
        self.standard_test_samples = None

        self.train_br_embeddings = None
        self.train_cm_embeddings = None
        self.valid_br_embeddings = None
        self.valid_cm_embeddings = None
        self.test_br_embeddings = None
        self.test_cm_embeddings = None

        self.train_loader = None
        self.valid_loader = None
        self.test_loader = None

        self.optimizer = None
        self.criterion = nn.BCEWithLogitsLoss()
        self.callback = None

    def SaveTF(self):
        self.model.save_weights(os.path.join(self.qa_model_save_path, 'checkpoint'))
        torch.save({'seq_len': self.seq_maxlen,
                    'embed_dim': self.part_dim,
                    'scaler': self.scaler},
                   os.path.join(self.qa_model_save_path, 'parameters'))
        print("-------------- The model has been saved! --------------")

    def LoadTF(self):
        dir_content = os.listdir(self.qa_model_save_path)
        checkpoint_dir = os.path.join(self.qa_model_save_path,
                                      os.listdir(self.qa_model_save_path)[dir_content.index("checkpoint")])
        parameter_dir = os.path.join(self.qa_model_save_path,
                                     os.listdir(self.qa_model_save_path)[dir_content.index("parameters")])
        parameters = torch.load(parameter_dir)
        self.model = GetQAAttentionTensor((parameters['seq_len'], parameters['embed_dim']),
                                          (parameters['seq_len'], parameters['embed_dim']))
        self.model.load_weights(checkpoint_dir)
        self.model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['AUC'])
        self.scaler = parameters['scaler']

        print("-------------- Load target model parameter successfully! --------------")

    def PreparePairedDataset(self, patch_list, train=False):
        random.seed(1)
        prefix = "../"
        bug_report_list = []
        commit_message_list = []
        dns_bug_report_list = []
        dns_commit_message_list = []
        candidate_bug_report_pool = set()
        for item in patch_list:
            correctness, proj, bug_id, tool = ExtractPatchInfo(item, self.dataset_name)
            key = "{}-{}".format(proj, bug_id).lower()
            candidate_bug_report_pool.add('.'.join(self.bug_report[key]))
        candidate_bug_report_pool = list(candidate_bug_report_pool)
        for item in patch_list:
            correctness, proj, bug_id, tool = ExtractPatchInfo(item, self.dataset_name)
            key = "{}-{}".format(proj, bug_id).lower()
            bug_report_list.append('.'.join(self.bug_report[key]))
            commit_message_list.append(self.commit_message[prefix + item])
            if tool == "dev":
                pool = copy.deepcopy(candidate_bug_report_pool)
                pool.remove('.'.join(self.bug_report[key]))
                dns_bug_report_list.append(random.choice(pool))
                dns_commit_message_list.append(self.commit_message[prefix + item])
        dataset1 = list(zip(bug_report_list, commit_message_list))
        if train:
            dataset2 = list(zip(dns_bug_report_list, dns_commit_message_list))
            dataset = dataset1 + dataset2
            dns_labels = [0] * len(dns_bug_report_list)
            return dataset, dns_labels
        else:
            return dataset1

    def PrepareData(self, train=True, test=True):
        def LoadFormatData(file_path):
            patches, labels = LoadPickleFile(file_path)
            filtered_patches = []
            filtered_labels = []
            for i in range(len(patches)):
                item = patches[i]
                correctness, proj, bug_id, tool = ExtractPatchInfo(item[0], self.dataset_name)
                key = "{}-{}".format(proj, bug_id).lower()
                if key in self.bug_report:
                    filtered_patches.append(item[0])
                    filtered_labels.append(labels[i])
            print("Filtered out {} patches for there are no corresponding bug reports.".format(
                str(len(patches) - len(filtered_patches))))
            return filtered_patches, filtered_labels

        self.bug_report = LoadJson(self.bug_report_path)
        self.commit_message = LoadPickleFile(self.message_path)
        if train:
            self.train_patches, self.train_labels = LoadFormatData(self.train_data_file)
            self.valid_patches, self.valid_labels = LoadFormatData(self.valid_data_file)
            print("Filtered Train Set:", len(self.train_labels))
            print("Filtered Valid Set:", len(self.valid_labels))
            self.standard_train_samples, developer_negative_labels = self.PreparePairedDataset(self.train_patches,
                                                                                               train=True)
            self.standard_train_labels = self.train_labels + developer_negative_labels
            self.standard_valid_samples = self.PreparePairedDataset(self.valid_patches)
            print("Standard Train Set:", len(self.standard_train_samples))
            print("Standard Valid Set:", len(self.standard_valid_samples))
        if test:
            self.test_patches, self.test_labels = LoadFormatData(self.test_data_file)
            print("Filtered Test Set:", len(self.test_labels))
            self.standard_test_samples = self.PreparePairedDataset(self.test_patches)
            print("Standard Test Set:", len(self.standard_test_samples))

    def GetEmbeddings(self, text):
        embeddings_all = []
        i = 0
        while i * self.embedding_batch_size < len(text):
            batched_text = text[i * self.embedding_batch_size:(i + 1) * self.embedding_batch_size]
            with torch.no_grad():
                enc = self.tokenizer(batched_text, return_tensors='pt', truncation=True, padding=True,
                                     max_length=self.embedding_max_length)
                enc = {k: v.to(self.device) for k, v in enc.items()}
                out = self.embedding_model(**enc).last_hidden_state  # [N, L, H]
                mask = enc['attention_mask'].unsqueeze(-1).type_as(out)  # [N, L, 1]
                emb = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)  # [N, H]
                embeddings_all.append(emb)
                i += 1
        embeddings_all = torch.cat(embeddings_all, dim=0)
        return embeddings_all

    def PrepareFeatures(self, train=True, test=True):
        if train:
            train_bug_report_list = [item[0] for item in self.standard_train_samples]
            train_commit_message_list = [item[1] for item in self.standard_train_samples]
            valid_bug_report_list = [item[0] for item in self.standard_valid_samples]
            valid_commit_message_list = [item[1] for item in self.standard_valid_samples]
            self.train_br_embeddings = self.GetEmbeddings(train_bug_report_list)
            self.train_cm_embeddings = self.GetEmbeddings(train_commit_message_list)
            self.valid_br_embeddings = self.GetEmbeddings(valid_bug_report_list)
            self.valid_cm_embeddings = self.GetEmbeddings(valid_commit_message_list)
        if test:
            test_bug_report_list = [item[0] for item in self.standard_test_samples]
            test_commit_message_list = [item[1] for item in self.standard_test_samples]
            self.test_br_embeddings = self.GetEmbeddings(test_bug_report_list)
            self.test_cm_embeddings = self.GetEmbeddings(test_commit_message_list)

    def PrepareQAInputDatasetTF(self, embeddings_br, embeddings_cm, labels, train=False):
        bug_report = np.asarray(embeddings_br.detach().cpu().numpy())
        commit_message = np.asarray(embeddings_cm.detach().cpu().numpy())
        labels = np.array(labels, dtype=float)

        features = np.concatenate((bug_report, commit_message), axis=1)
        if train:
            self.scaler = StandardScaler().fit(features)
        x_std = self.scaler.transform(features)

        embed_dim = bug_report.shape[1]
        assert embed_dim % self.seq_maxlen == 0, "Embedding dim must be divisible by 64"
        part_dim = embed_dim // self.seq_maxlen
        if train:
            self.part_dim = part_dim

        x_q = x_std[:, :embed_dim]
        x_a = x_std[:, embed_dim:]
        x_q = x_q.reshape((x_q.shape[0], self.seq_maxlen, part_dim))
        x_a = x_a.reshape((x_a.shape[0], self.seq_maxlen, part_dim))

        return x_q, x_a, labels

    def EvaluateTF(self, working_mode="train"):
        if working_mode == "test":
            x_q, x_a, y = self.PrepareQAInputDatasetTF(self.test_br_embeddings, self.test_cm_embeddings,
                                                       self.test_labels, train=True)
            patches = self.test_patches
        else:
            x_q, x_a, y = self.PrepareQAInputDatasetTF(self.valid_br_embeddings, self.valid_cm_embeddings,
                                                       self.valid_labels, train=True)
            patches = self.valid_patches

        y_pred = self.model.predict([x_q, x_a])[:, 0]

        return evl(y, y_pred, threshold=self.threshold, return_raw=True), patches

    def ReturnBestPerformance(self):
        return [self.max_tn, self.max_fp, self.max_fn, self.max_tp, self.max_acc, self.max_prc, self.max_rc,
                self.max_f1, self.max_auc_]

    def TrainTF(self):
        print("-------------- start training ---------------")
        # TensorFlow version
        x_train_q, x_train_a, y_train = self.PrepareQAInputDatasetTF(self.train_br_embeddings, self.train_cm_embeddings,
                                                                     self.standard_train_labels, train=True)
        self.model = GetQAAttentionTensor((self.seq_maxlen, self.part_dim), (self.seq_maxlen, self.part_dim))
        self.callback = [keras.callbacks.EarlyStopping(monitor='val_auc', patience=1, mode="max", verbose=0), ]
        self.model.fit([x_train_q, x_train_a], y_train, callbacks=self.callback, validation_split=0.2,
                       batch_size=self.train_batch_size, epochs=self.max_epochs, )
        self.SaveTF()
        print("-------------- training finished ---------------")

    def TestTF(self):
        return self.EvaluateTF(working_mode="test")

    def RunTrainPipeline(self):
        self.PrepareData(test=False)
        self.PrepareFeatures(test=False)
        self.TrainTF()
        return self.EvaluateTF()

    def RunTestPipeline(self):
        self.PrepareData(train=False)
        self.PrepareFeatures(train=False)
        self.LoadTF()
        return self.TestTF()
