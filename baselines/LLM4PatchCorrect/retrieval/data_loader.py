import pickle
import re
from torch.utils.data import Dataset
from transformers import AutoTokenizer


def load_sts_data_unsup(path):
    with open(path, 'r', encoding='utf-8') as f:
        data_source = list()
        for line in f:
            line_split = line.strip().split("\n")
            data_source.append(line_split)
        return data_source


def load_diff_data_unsup(path):
    with open(path, 'rb') as f:
        data_source = list()
        data_list = pickle.load(f)
        for line in data_list:
            line = re.sub(r"\n", " ", line)
            line = re.sub(r"\s+", " ", line)
            data_source.append([line])
        return data_source


class TrainDataset(Dataset):
    def __init__(self, data, tokenizer, max_len=512):
        self.data = data
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        text = self.data[index][0] if isinstance(self.data[index], list) else self.data[index]
        tokens = self.tokenizer([text, text], max_length=self.max_len,
                                truncation=True, padding='max_length', return_tensors='pt')
        return tokens


class TestDataset(Dataset):
    def __init__(self, data, tokenizer, max_len=512):
        self.data = data
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def text2id(self, text):
        return self.tokenizer(text, max_length=self.max_len,
                              truncation=True, padding='max_length', return_tensors='pt')

    def __getitem__(self, index):
        da = self.data[index]
        return self.text2id([da[0]]), self.text2id([da[1]]), int(da[2])