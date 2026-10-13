from rdkit import Chem

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm

from rdkit.Chem import rdMolDescriptors
from rdkit.Chem import Descriptors
from rdkit.Chem.rdMolDescriptors import CalcNumHBA
from rdkit.Chem.rdMolDescriptors import CalcNumHBD
from rdkit.Chem import MACCSkeys
from sklearn.preprocessing import MinMaxScaler
# from mordred import Calculator, descriptors
from tqdm.notebook import tqdm
import os
import matplotlib.pyplot as plt


from pathlib import Path
import os


from sklearn.model_selection import train_test_split

class CallBack():
    def __init__(self, patience=20, delta=0.0, save_full_param= False, optimal_path='./ckpt/opt_checkpoint.pt', last_path='./ckpt/last_ckpt.pt'):
        self.patience = patience
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.delta = delta
        self.save_full_param = save_full_param
        self.opt_path = str(optimal_path)
        self.last_path = str(last_path)
        if self.save_full_param:
            self.save_last_checkpoint = self.save_last_checkpoint_full
        else:
            self.save_last_checkpoint = self.save_last_checkpoint_fast

    def __call__(self, epoch, model, optimizer, scheduler, train_loss, train_r2, valid_loss, valid_r2):
        # save last checkpoint
        self.save_last_checkpoint(epoch, model, optimizer, scheduler, train_loss, train_r2, valid_loss, valid_r2) 

        # save optimal checkpoint
        score = valid_loss[-1]
        if self.best_score is None:
            self.best_score = score
            self.save_optimal_checkpoint(epoch, model, train_loss, train_r2, valid_loss, valid_r2)
        elif score >= self.best_score - self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_optimal_checkpoint(epoch, model, train_loss, train_r2, valid_loss, valid_r2)
            self.counter = 0

        return self.early_stop

    def save_optimal_checkpoint(self, epoch, model, train_loss, train_r2, valid_loss, valid_r2):
        # 저장 도중 중단되어 checkpoint가 손상되는 것을 막기 위해 임시 파일에 먼저 저장
        temp_path = self.opt_path + '.tmp'
        torch.save({'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'train_loss': train_loss[-1],
                    'train_r2': train_r2[-1],
                    'valid_loss': valid_loss[-1],
                    'valid_r2': valid_r2[-1]},
                   temp_path)
        os.replace(temp_path, self.opt_path)

    
    def save_last_checkpoint_full(self, epoch, model, opt, sch, train_loss, train_r2, valid_loss, valid_r2):
        # 메 epoch 마다 model, optimizer, scheduler 파라미터를 저장
        # 느리지만, 중단 위치에서 이어서 학습 가능함
        temp_path = self.last_path + '.tmp'
        torch.save({'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': opt.state_dict(),
                    'scheduler_state_dict': sch.state_dict(),
                    'train_loss': train_loss,
                    'train_r2': train_r2,
                    'valid_loss': valid_loss,
                    'valid_r2': valid_r2},
                temp_path)
        os.replace(temp_path, self.last_path)

    def save_last_checkpoint_fast(self, epoch, model, opt, sch, train_loss, train_r2, valid_loss, valid_r2):
        # 파라미터는 저장 안함 : 훨씬 빠름
        temp_path = self.last_path + '.tmp'
        torch.save({'epoch': epoch,
                    'train_loss': train_loss,
                    'train_r2': train_r2,
                    'valid_loss': valid_loss,
                    'valid_r2': valid_r2},
                temp_path)
        os.replace(temp_path, self.last_path)
