import sys
import argparse

from tqdm import tqdm
from loguru import logger
import os
import numpy as np
from scipy.stats import spearmanr

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from data_loader import TrainDataset, TestDataset, load_sts_data_unsup, load_diff_data_unsup
from simcse_model import SimcseModel, simcse_unsup_loss
from transformers import BertModel, BertConfig, BertTokenizer, AutoTokenizer, AutoModel, AutoConfig


def train(model, train_dl, dev_dl, optimizer, device, save_path, tokenizer, config, epoch, accumulation_steps):
    model.train()
    best = -1
    previous_batch_idx = 0
    for ep in range(epoch):
        print('Epoch: ', ep)
        for batch_idx, source in enumerate(tqdm(train_dl), start=1):
            batch_idx += previous_batch_idx
            # [batch, 2, seq_len] -> [batch * 2, sql_len]
            real_batch_num = source.get('input_ids').shape[0]
            input_ids = source.get('input_ids').view(real_batch_num * 2, -1).to(device)
            attention_mask = source.get('attention_mask').view(real_batch_num * 2, -1).to(device)

            out = model(input_ids, attention_mask)
            loss = simcse_unsup_loss(out, device)
            optimizer.zero_grad()
            loss.backward()

            # Optimize every accumulation_steps iterations
            if ((batch_idx+1) % accumulation_steps == 0) or (batch_idx == len(train_dl)):
                optimizer.step()
                optimizer.zero_grad()

            if batch_idx % 100 == 0:
                logger.info(f'loss: {loss.item():.4f}')

                pt_save_directory = save_path + '/best/'
                if not os.path.exists(pt_save_directory):
                    os.makedirs(pt_save_directory)

                corrcoef = evaluation(model, dev_dl, device)
                logger.info(f"corrcoef: {corrcoef:.4f} in batch: {batch_idx}")
                model.train()
                if best < corrcoef:
                    best = corrcoef
                    logger.info(f"higher corrcoef: {best:.4f} in batch: {batch_idx}, save model")
                    tokenizer.save_pretrained(pt_save_directory)
                    config.save_pretrained(pt_save_directory)
                    torch.save(model.state_dict(), pt_save_directory + '/pytorch_model.bin')

                    # Rename the key in model parameters for compatibility
                    import copy
                    state_dict = copy.deepcopy(model.state_dict())
                    state_dict2 = copy.deepcopy(model.state_dict())
                    keys = []
                    for key in state_dict:
                        keys.append(key)
                    for k in keys:
                        state_dict[k.split('.', 1)[-1]] = state_dict2[k]
                        state_dict.pop(k)
                    torch.save(state_dict, pt_save_directory + '/pytorch_model.bin')
        previous_batch_idx = batch_idx
        print('updated previous_batch_idx into', previous_batch_idx)


def evaluation(model, dataloader, device):
    model.eval()
    sim_tensor = torch.tensor([], device=device)
    label_array = np.array([])
    with torch.no_grad():
        for source, target, label in dataloader:
            # source        [batch, 1, seq_len] -> [batch, seq_len]
            source_input_ids = source.get('input_ids').squeeze(1).to(device)
            source_attention_mask = source.get('attention_mask').squeeze(1).to(device)
            source_pred = model(source_input_ids, source_attention_mask)

            # target        [batch, 1, seq_len] -> [batch, seq_len]
            target_input_ids = target.get('input_ids').squeeze(1).to(device)
            target_attention_mask = target.get('attention_mask').squeeze(1).to(device)
            target_pred = model(target_input_ids, target_attention_mask)

            # concat
            sim = F.cosine_similarity(source_pred, target_pred, dim=-1)
            sim_tensor = torch.cat((sim_tensor, sim), dim=0)
            label_array = np.append(label_array, np.array(label))
    # corrcoef
    return spearmanr(label_array, sim_tensor.cpu().numpy()).correlation


def load_validation_data(data_path):
    valid_file = os.path.join(data_path, "valid.txt")
    if os.path.exists(valid_file):
        with open(valid_file, 'r', encoding='utf-8') as f:
            data_source = []
            for line in f:
                parts = line.strip().split("|SpecialSeperatorForDevSet|")
                if len(parts) >= 4:
                    data_source.append((parts[1], parts[2], parts[3]))
        return data_source
    else:
        logger.warning("Validation data not found, creating dummy data for testing")
        return [("dummy code 1", "dummy code 2", "1")] * 100


def main(args):
    args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    train_path = args.train_data_path

    test_data_source = load_validation_data(args.data_path)

    # Handle local model path
    if os.path.exists(args.pretrain_model_path):
        # Local path - use local_files_only
        tokenizer = AutoTokenizer.from_pretrained(args.pretrain_model_path, local_files_only=True)
        config = AutoConfig.from_pretrained(args.pretrain_model_path, local_files_only=True)
    else:
        # Remote model name
        tokenizer = AutoTokenizer.from_pretrained(args.pretrain_model_path)
        config = AutoConfig.from_pretrained(args.pretrain_model_path)

    if args.un_supervise:
        train_data_source = load_diff_data_unsup(train_path)
        train_sents = [data[0] for data in train_data_source]
        train_dataset = TrainDataset(train_sents, tokenizer, max_len=args.max_length)

    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    test_dataset = TestDataset(test_data_source, tokenizer, max_len=args.max_length)
    test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)

    assert args.pooler in ['cls', "pooler", "last-avg", "first-last-avg"]
    model = SimcseModel(pretrained_model=args.pretrain_model_path, pooling=args.pooler, dropout=args.dropout).to(
        args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    epoch = args.epoch_num
    accumulation_steps = args.accumulation_steps

    save_path = args.save_path + '_' + args.pooler + '_dropout_' + str(args.dropout) + "/"
    print(f"Model will be saved to: {save_path}")

    train(model, train_dataloader, test_dataloader, optimizer, args.device, save_path, tokenizer, config, epoch, accumulation_steps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default='gpu', help="gpu or cpu")
    parser.add_argument("--save_path", type=str, default='./pretrained_retrieval_model')
    parser.add_argument("--un_supervise", type=bool, default=True)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--accumulation_steps", type=int, default=4)
    parser.add_argument("--epoch_num", type=int, default=3)
    parser.add_argument("--max_length", type=int, default=480, help="max length of input sentences")
    parser.add_argument("--data_path", type=str, default="./data/")
    parser.add_argument("--train_data_path", type=str, default="./data/code_change_list.pkl",
                        help="Path to ManySStuBs4J pickle file")
    parser.add_argument("--pretrain_model_path", type=str,
                        default="microsoft/codebert-base-mlm")
    parser.add_argument("--pooler", type=str, choices=['cls', "pooler", "last-avg", "first-last-avg"],
                        default='last-avg', help='which pooler to use')

    args = parser.parse_args()

    # Setup logging
    os.makedirs('./logs', exist_ok=True)
    logger.add("./logs/train.log")
    logger.info(args)
    main(args)
