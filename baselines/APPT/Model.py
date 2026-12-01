from torch import nn
from transformers import AutoModel
import torch


class Model(torch.nn.Module):
    def __init__(self, splicing_method, model_path, input_size, hidden_size, num_layers, dropout, num_classes):
        super(Model, self).__init__()
        self.splicingMethod = splicing_method
        self.bert = AutoModel.from_pretrained(model_path)

        for param in self.bert.parameters():
            param.requires_grad = True

        input_time = {'cat': 2, 'add': 1, 'sub': 1, 'mul': 1, 'mix': 5}
        self.lstm = nn.LSTM(input_size=input_size * input_time[self.splicingMethod],
                            hidden_size=hidden_size, num_layers=num_layers, batch_first=True,
                            dropout=dropout, bias=True, bidirectional=True)
        self.lstm.flatten_parameters()
        # dropout
        self.dropout = nn.Dropout(dropout)
        # linear
        self.fc = nn.Linear(hidden_size * 2,
                            num_classes)

    def add(self, text1, text2):
        return torch.add(text1, text2)

    def subtraction(self, text1, text2):
        return torch.sub(text1, text2)

    def multiplication(self, text1, text2):
        return torch.mul(text1, text2)

    def cosion(self, text1, text2):
        return torch.cosine_similarity(text1, text2)

    def euclid(self, text1, text2):
        return torch.pairwise_distance(text1, text2)

    def cat_features(self, text1, text2):
        addition = self.add(text1, text2)
        subtract = self.subtraction(text1, text2)
        multiple = self.multiplication(text1, text2)
        cos = self.cosion(text1, text2).unsqueeze(1)
        eu = self.euclid(text1, text2).unsqueeze(1)

        fe = torch.cat((text1, text2, addition, subtract, multiple), dim=2)
        return fe

    def forward(self, input_ids_1, attention_mask_1, input_ids_2, attention_mask_2):
        output1 = self.bert(input_ids_1, attention_mask=attention_mask_1)[0]
        output2 = self.bert(input_ids_2, attention_mask=attention_mask_2)[0]

        # [t1,t2,t1-t2,t1*t2]
        if self.splicingMethod == 'cat':
            output = torch.cat((output1, output2), dim=2)
        elif self.splicingMethod == 'add':
            output = self.add(output1, output2)
        elif self.splicingMethod == 'sub':
            output = self.subtraction(output1, output2)
        elif self.splicingMethod == 'mul':
            output = self.multiplication(output1, output2)
        elif self.splicingMethod == 'mix':
            output = self.cat_features(output1, output2)

        out, _ = self.lstm(output)

        out = out[:, -1, :]
        out = self.fc(out).squeeze(-1)

        return out
