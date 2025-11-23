import torch
import os
import torch.nn as nn
import pandas as pd
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import re
import sentencepiece as spm


class TextPipeline:
    def __init__(self, sp_model_path, max_len):
        self.max_len = max_len
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(sp_model_path)

    def normalize(self, text):
        text = text.lower()
        text = re.sub(r"[^a-z0-9 ]+", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def encode(self, text):
        text = self.normalize(text)
        tokens = self.sp.encode(text, out_type=int)

        if len(tokens) > self.max_len:
            tokens = tokens[:self.max_len]
        else:
            tokens = tokens + [0] * (self.max_len - len(tokens))

        return tokens


class CustomDataset(Dataset):
    def __init__(self, data_path, percent, text_pipeline):
        df = pd.read_csv(data_path)
        n = int(len(df) * (percent / 100))
        self.data = df.iloc[:n]
        self.text_pipeline = text_pipeline

        # ROOT DIRECTORY WHERE IMAGES ARE STORED
        self.root = r"C:\Users\csaib\OneDrive\Documents\image to text\images"

    def make_ip_op_pair(self, sentence):
        ip_sentence = [1] + sentence[:-1]
        op_sentence = sentence
        return ip_sentence, op_sentence

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image_path = self.data.iloc[idx].image_path
        caption = self.data.iloc[idx].caption

        # --- FIX IMAGE PATH ---
        rel_path = str(image_path).strip()      # remove spaces
        rel_path = rel_path.replace("\\", "/")  # normalize slashes

        full_path = os.path.join(self.root, rel_path)

        # load image
        image = Image.open(full_path).convert("RGB")
        image = image.resize((128, 128))
        image = np.array(image, dtype=np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1)

        # encode caption
        sentence = self.text_pipeline.encode(caption)
        ip, op = self.make_ip_op_pair(sentence)

        ip = torch.tensor(ip).unsqueeze(0)   # (1, T)
        op = torch.tensor(op).unsqueeze(0)   # (1, T)

        return {'image': image, 'ips': ip, 'ops': op}


def load_dataset(data_path, percent):
    text_pipeline = TextPipeline("bpe.model", max_len=20)
    return CustomDataset(data_path, percent, text_pipeline)
