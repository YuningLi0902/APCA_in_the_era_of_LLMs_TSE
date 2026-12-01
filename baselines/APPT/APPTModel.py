import os
import sys

import numpy as np

import torch
from pathlib import Path
from torch.utils.data import DataLoader
try:
    from transformers import AutoTokenizer, AdamW
except:
    from transformers import AutoTokenizer
    from torch.optim import AdamW

ROOT_DIR = Path(__file__).parent.parent.parent
sys.path.append(str(ROOT_DIR))
from util.EvalHelper import evl
from util.FileHelper import LoadPickleFile
from util.PatchHelper import ExtractPatchContentAPPTStyle
from baselines.APPT.DataLoader import Dataset
from baselines.APPT.Model import Model


class APPTModel(object):
    def __init__(self, model_save_target, model_path="default", train_data_file="default", valid_data_file="default",
                 test_data_file="default"):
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
        self.model_save_target = model_save_target

        self.cutMethod = "headTail"
        # self.cutMethod = "head"
        # self.cutMethod = "tail"
        # self.cutMethod = "mid"
        self.splicingMethod = 'cat'
        # self.splicingMethod = 'add'
        # self.splicingMethod = 'sub'
        # self.splicingMethod = 'mul'
        # self.splicingMethod = 'mix'

        self.tokenizer_func = {"headTail": self.TokenizerHeadTail, "head": self.TokenizerHead,
                               "tail": self.TokenizerTail, "mid": self.TokenizerMid}
        self.encode_function = self.tokenizer_func[self.cutMethod]

        self.max_length = 512
        self.input_size = 768
        self.hidden_size = 256
        self.num_layers = 2
        self.dropout = 0.5
        self.num_classes = 1
        self.train_batch_size = 16
        self.valid_batch_size = 1
        self.test_batch_size = 1
        self.max_epoch = 50

        self.use_cuda = True
        torch.cuda.empty_cache()
        self.model = Model(
            splicing_method=self.splicingMethod,
            model_path=self.model_path,
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
            num_classes=self.num_classes
        )
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.device_ids = [0, 1]
        self.model = torch.nn.DataParallel(self.model, device_ids=self.device_ids)
        self.model.eval()

        self.optim = AdamW(self.model.parameters(), lr=5e-5)
        self.loss_function = torch.nn.BCEWithLogitsLoss()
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
        self.train_dataset = None
        self.valid_dataset = None
        self.test_dataset = None
        self.train_loader = None
        self.valid_loader = None
        self.test_loader = None
        self.eval_labels = None
        self.eval_preds = None
        self.eval_paths = None

    def TokenizerHeadTail(self, text):
        encoding = self.tokenizer(text, padding=True)
        if len(encoding['input_ids']) > self.max_length:
            half_length = int(self.max_length / 2)
            encoding['input_ids'] = encoding['input_ids'][:half_length] + encoding['input_ids'][-half_length:]
            encoding['attention_mask'] = encoding['attention_mask'][:half_length] + encoding['attention_mask'][
                                                                                    -half_length:]
            encoding.pop('token_type_ids')
        else:
            encoding['input_ids'] = encoding['input_ids'] + [0 for i in range(len(encoding['input_ids']),
                                                                              self.max_length)]
            encoding['attention_mask'] = encoding['attention_mask'] + [0 for i in
                                                                       range(len(encoding['attention_mask']),
                                                                             self.max_length)]
            encoding.pop('token_type_ids')
        return encoding

    def TokenizerHead(self, text):
        encoding = self.tokenizer(text, padding=True)
        if len(encoding['input_ids']) > self.max_length:
            encoding['input_ids'] = encoding['input_ids'][:self.max_length - 1] + encoding['input_ids'][-1:]
            encoding['attention_mask'] = encoding['attention_mask'][:self.max_length - 1] + encoding['attention_mask'][-1:]
            encoding.pop('token_type_ids')
        else:
            encoding['input_ids'] = encoding['input_ids'] + [0 for i in range(len(encoding['input_ids']),
                                                                              self.max_length)]
            encoding['attention_mask'] = encoding['attention_mask'] + [0 for i in
                                                                       range(len(encoding['attention_mask']),
                                                                             self.max_length)]
            encoding.pop('token_type_ids')
        return encoding

    def TokenizerTail(self, text):
        encoding = self.tokenizer(text, padding=True)
        if len(encoding['input_ids']) > self.max_length:
            encoding['input_ids'] = encoding['input_ids'][:1] + encoding['input_ids'][-self.max_length + 1:]
            encoding['attention_mask'] = encoding['attention_mask'][:1] + encoding['attention_mask'][-self.max_length + 1:]
            encoding.pop('token_type_ids')
        else:
            encoding['input_ids'] = encoding['input_ids'] + [0 for i in range(len(encoding['input_ids']), self.max_length)]
            encoding['attention_mask'] = encoding['attention_mask'] + [0 for i in
                                                                       range(len(encoding['attention_mask']),
                                                                             self.max_length)]
            encoding.pop('token_type_ids')
        return encoding

    def TokenizerMid(self, text):
        encoding = self.tokenizer(text, padding=True)
        if len(encoding['input_ids']) > self.max_length:
            encoding['input_ids'] = encoding['input_ids'][(len(encoding['input_ids']) - self.max_length) // 2: (len(
                encoding['input_ids']) + self.max_length) // 2]
            encoding['attention_mask'] = encoding['attention_mask'][
                                         (len(encoding['input_ids']) - self.max_length) // 2: (len(
                                             encoding['input_ids']) + self.max_length) // 2]
            encoding.pop('token_type_ids')
        else:
            encoding['input_ids'] = encoding['input_ids'] + [0 for i in range(len(encoding['input_ids']),
                                                                              self.max_length)]
            encoding['attention_mask'] = encoding['attention_mask'] + [0 for i in
                                                                       range(len(encoding['attention_mask']),
                                                                             self.max_length)]
            encoding.pop('token_type_ids')
        return encoding

    def Save(self):
        for checkpoint in os.listdir(self.model_save_target):
            if checkpoint.startswith("checkpoint"):
                os.remove(os.path.join(self.model_save_target, checkpoint))
        torch.save({
            'model_state_dict': self.model.module.state_dict(),
            'optimizer_state_dict': self.optim.state_dict()
        }, os.path.join(self.model_save_target, 'checkpoint' + str(self.best_epoch)))
        print("-------------- The model has been saved! --------------")

    def Load(self):
        file_list = os.listdir(self.model_save_target)
        model_file = None
        for item in file_list:
            if item.startswith("checkpoint"):
                model_file = item
                break
        checkpoint = torch.load(os.path.join(self.model_save_target, model_file),
                                map_location=torch.device(self.device))
        self.model.module.load_state_dict(checkpoint["model_state_dict"])
        print("-------------- Load target model parameter successfully! --------------")

    def PrepareData(self, train=True, test=True):
        def LoadFormatData(file_path):
            patches, labels = LoadPickleFile(file_path)
            patches = [path[0] for path in patches]
            texts_1, texts_2 = ExtractPatchContentAPPTStyle(patches)
            texts_1 = [text.lower() for text in texts_1]
            texts_2 = [text.lower() for text in texts_2]
            return patches, labels, texts_1, texts_2

        if train:
            self.train_patches, self.train_labels, self.train_texts_1, self.train_texts_2 = LoadFormatData(self.train_data_file)
            self.valid_patches, self.valid_labels, self.valid_texts_1, self.valid_texts_2 = LoadFormatData(self.valid_data_file)
            print("Train Set:", len(self.train_labels))
            print("Valid Set:", len(self.valid_labels))
            self.train_dataset = Dataset(self.encode_function, self.tokenizer, self.max_length, self.train_texts_1,
                                         self.train_texts_2, self.train_labels, patch_path=self.train_patches)
            self.valid_dataset = Dataset(self.encode_function, self.tokenizer, self.max_length, self.valid_texts_1,
                                         self.valid_texts_2, self.valid_labels, patch_path=self.valid_patches)
            self.train_loader = DataLoader(self.train_dataset, batch_size=self.train_batch_size, shuffle=True)
            self.valid_loader = DataLoader(self.valid_dataset, batch_size=self.valid_batch_size, shuffle=True)
        if test:
            self.test_patches, self.test_labels, self.test_texts_1, self.test_texts_2 = LoadFormatData(self.test_data_file)
            print("Test Set:", len(self.test_labels))
            self.test_dataset = Dataset(self.encode_function, self.tokenizer, self.max_length, self.test_texts_1,
                                        self.test_texts_2, self.test_labels, patch_path=self.test_patches)
            self.test_loader = DataLoader(self.test_dataset, batch_size=self.test_batch_size, shuffle=True)

    def Evaluate(self, working_mode="train"):
        if working_mode == "test":
            loader = self.test_loader
        else:
            loader = self.valid_loader

        y_true = []
        y_score = []
        patch_paths = []
        with torch.no_grad():
            for batch in loader:
                input_ids_1 = batch['input_ids_1'].to(self.device)
                attention_mask_1 = batch['attention_mask_1'].to(self.device)
                input_ids_2 = batch['input_ids_2'].to(self.device)
                attention_mask_2 = batch['attention_mask_2'].to(self.device)
                labels = batch['labels'].to(self.device)
                patch_path = batch['patch_path'][0]

                out = torch.sigmoid(self.model(input_ids_1, attention_mask_1, input_ids_2, attention_mask_2))

                y_true.append(labels.item())
                y_score.append(out.item())
                patch_paths.append(patch_path)

        return evl(y_true, y_score, return_raw=True), patch_paths

    def ReturnBestPerformance(self):
        return (self.max_tn, self.max_fp, self.max_fn, self.max_tp, self.max_acc, self.max_prc, self.max_rc,
                self.max_f1, self.max_auc_, self.eval_labels, self.eval_preds), self.eval_paths

    def Train(self):
        print("-------------- start training ---------------")
        self.model.train()
        for epoch in range(self.max_epoch):
            print("========= epoch:", epoch, '==============')
            step = 0
            losses = []
            for batch in self.train_loader:
                step += 1
                self.optim.zero_grad()

                input_ids_1 = batch['input_ids_1'].to(self.device)
                attention_mask_1 = batch['attention_mask_1'].to(self.device)
                input_ids_2 = batch['input_ids_2'].to(self.device)
                attention_mask_2 = batch['attention_mask_2'].to(self.device)
                labels = batch['labels'].to(self.device)
                out = self.model(input_ids_1, attention_mask_1, input_ids_2, attention_mask_2)
                loss = self.loss_function(out, labels.float())

                print('[', step, '/', len(self.train_loader), ']', "loss:", format(loss.item(), '.3f'))
                losses.append(loss.item())
                loss.backward()
                self.optim.step()
            print(np.mean(losses))

            if epoch % 1 == 0:
                self.model.eval()
                result, paths = self.Evaluate()
                self.model.train()
                if self.max_acc < result[4]:
                    self.max_tn = result[0]
                    self.max_fp = result[1]
                    self.max_fn = result[2]
                    self.max_tp = result[3]
                    self.max_acc = result[4]
                    self.max_prc = result[5]
                    self.max_rc = result[6]
                    self.max_f1 = result[7]
                    self.max_auc_ = result[8]
                    self.eval_labels = result[9]
                    self.eval_preds = result[10]
                    self.eval_paths = paths
                    self.best_epoch = epoch
                    self.Save()

    def RunTrainPipeline(self):
        self.PrepareData(test=False)
        self.Train()
        return self.ReturnBestPerformance()

    def RunTestPipeline(self):
        self.PrepareData(train=False)
        self.Load()
        return self.Evaluate(working_mode="test")
