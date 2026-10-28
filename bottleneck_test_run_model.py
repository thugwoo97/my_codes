
from rdkit import Chem

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch.utils.data import Subset
from torch_geometric.data import InMemoryDataset
from torch_geometric.loader import DataLoader

import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.nn as pyg_nn
from torch_geometric.nn import SimpleConv
from torch_geometric.data import Batch
from tqdm.auto import tqdm
import os
import time  # [시간 측정 추가] 경과 시간 측정용


def r2_score(preds, targets):
    nan_mask = ~torch.isnan(targets)
    preds = preds[nan_mask]
    targets = targets[nan_mask]
    mean = targets.mean()
    ss_res = torch.sum((targets - preds) ** 2)
    ss_tot = torch.sum((targets - mean) ** 2)
    return 1 - (ss_res / (ss_tot + 1e-12))


class Run_deep_Rf():

    def __init__(self, device, relay, model, loss_fn, loss_r2, optimizer, scheduler, callback, log_path, last_ckpt_path, early_stopping=False, total_epoch = 1000):

        # relay : True or False --> True 일 경우 이어서 학습
        self.device = device
        self.relay = relay
        self.model = model
        self.loss_fn = loss_fn
        self.loss_r2 = loss_r2
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.callback = callback
        self.log_path = log_path
        self.last_ckpt_path = last_ckpt_path
        self.start_epoch = 0
        self.total_epoch = total_epoch
        self.error_log_train= []
        self.r2_log_train=[]
        self.error_log_valid = []
        self.r2_log_valid=[]
        self.early_stopping = early_stopping

        if self.relay:
            self.last_ckpt = torch.load(self.last_ckpt_path)
            self.model.load_state_dict(self.last_ckpt['model_state_dict'])
            self.optimizer.load_state_dict(self.last_ckpt['optimizer_state_dict'])
            self.scheduler.load_state_dict(self.last_ckpt['scheduler_state_dict'])
            self.start_epoch = self.last_ckpt['epoch']+1
            self.error_log_train = self.last_ckpt.get('train_loss', [])
            self.r2_log_train = self.last_ckpt.get('train_r2', [])
            self.error_log_valid = self.last_ckpt.get('valid_loss', [])
            self.r2_log_valid = self.last_ckpt.get('valid_r2', [])

            if self.start_epoch >=  self.total_epoch:
                raise ValueError(f'총 epoch: {self.total_epoch}가 이전에 저장된 epoch: {self.start_epoch} 보다 작음')

    def __call__(self, train_loader, valid_loader):


# ####################################################################################################################      
        # [시간 측정 추가] GPU가 CUDA인 경우 비동기 연산 완료를 기다리는 보조 함수
        def sync_gpu():
            if torch.device(self.device).type == 'cuda':
                torch.cuda.synchronize(self.device)
######################################################################################################################      
        for epoch in tqdm(range(self.start_epoch, self.total_epoch)):

# ####################################################################################################################      
            # [시간 측정 추가] 이전 GPU 작업이 끝난 뒤 Epoch 전체 시간 측정 시작
            sync_gpu()
            epoch_start = time.perf_counter()
######################################################################################################################      
            self.model.train()
            train_out_all=[]
            train_label_all=[]
            valid_out_all=[]
            valid_label_all=[]

            # 기존 Run_model.py와 달리 이 모델은 compound/eluent 세 그래프가
            # 아니라 유기금속 complex 그래프 하나만 입력받음.
            for data_batch_train in train_loader:
                data_train_batch = data_batch_train.to(self.device)
                out = self.model(data_train_batch)
                self.optimizer.zero_grad()
                loss = self.loss_fn(out, data_train_batch.y)
                loss.backward()
                self.optimizer.step()

            # Train 모드에서 수집한 예측값과 분리
            # 종종 특정 상황(ex.초기 embedding레이어 transfer, head 파라미터는 초기화) dropout, batchnorm 때문에 같은 train set이라도 예측 성능이 굉장히 달라지므로
            train_out_eval = []
            train_label_eval = []

            self.model.eval()
            with torch.no_grad():

                for data_batch_train in train_loader:
                    data_train_batch = data_batch_train.to(self.device)
                    out = self.model(data_train_batch)

                    train_out_eval.append(out.detach().view(-1, out.shape[-1]))
                    train_label_eval.append(data_train_batch.y.detach().view(-1, data_train_batch.y.shape[-1]))

                train_out_eval = torch.cat(train_out_eval, dim=0)
                train_label_eval = torch.cat(train_label_eval, dim=0)
                train_epoch_MAE_eval = self.loss_fn(train_out_eval, train_label_eval, purpose='lookup')
                self.error_log_train.append(train_epoch_MAE_eval.item())
                train_epoch_r2_eval = self.loss_r2(train_out_eval, train_label_eval)
                self.r2_log_train.append(train_epoch_r2_eval.item())

                for data_batch_valid in valid_loader:
                    data_valid_batch = data_batch_valid.to(self.device)
                    pred = self.model(data_valid_batch)

                    valid_out_all.append(pred.detach().view(-1))
                    valid_label_all.append(data_valid_batch.y.detach().view(-1))

            valid_out_all = torch.cat(valid_out_all, dim=0)
            valid_label_all = torch.cat(valid_label_all, dim=0)
            valid_epoch_MAE = self.loss_fn(valid_out_all, valid_label_all, purpose = 'lookup')
            self.error_log_valid.append(valid_epoch_MAE.item())
            valid_epoch_r2 = self.loss_r2(valid_out_all, valid_label_all)
            self.r2_log_valid.append(valid_epoch_r2.item())

            # schedular
            self.scheduler.step()

            # Early stop & callback
# ####################################################################################################################      
            # [시간 측정 추가] Callback 직전까지 완료한 GPU 작업을 제외하고 측정 시작
            sync_gpu()
            callback_start = time.perf_counter()
######################################################################################################################      
            early_stop = self.callback(epoch, self.model, self.optimizer, self.scheduler,
                           train_loss = self.error_log_train,
                           train_r2 = self.r2_log_train,
                           valid_loss = self.error_log_valid,
                           valid_r2 = self.r2_log_valid)
# ####################################################################################################################      
            # [시간 측정 추가] Callback 경과 시간 계산 (GPU 작업 동기화 포함)
            sync_gpu()
            callback_time = time.perf_counter() - callback_start
######################################################################################################################      
            print(f'Epoch : {epoch+1} | Train_loss : {self.error_log_train[-1]:.4f}, Train_r2 : {self.r2_log_train[-1]:.4f} | Valid_loss : {self.error_log_valid[-1]:.4f}, Valid_r2 : {self.r2_log_valid[-1]:.4f}')

            logging_path = self.log_path + '/train&valid_logging.txt'
            with open(logging_path, 'w') as f:

                f.write(f'Epoch : {epoch+1} | Train_loss : {self.error_log_train[-1]:.4f}, Train_r2 : {self.r2_log_train[-1]:.4f} | Valid_loss : {self.error_log_valid[-1]:.4f}, Valid_r2 : {self.error_log_valid[-1]:.4f}')

# ####################################################################################################################                
            # [시간 측정 추가] 파일 로그 작성까지 포함한 Epoch 전체 경과 시간 계산
            sync_gpu()
            epoch_time = time.perf_counter() - epoch_start
            callback_ratio = (callback_time / epoch_time * 100) if epoch_time > 0 else 0.0

            # [시간 측정 추가] 첫 Epoch, 50 Epoch 간격, Early Stopping 직전에 측정 결과 출력
            if (epoch == self.start_epoch or (epoch + 1) % 10 == 0
                    or (early_stop and self.early_stopping)):
                print(f'[시간 측정] Epoch {epoch + 1}: 전체 {epoch_time:.4f}초 | '
                      f'Callback {callback_time:.4f}초 | 비율 {callback_ratio:.1f}%')
######################################################################################################################      
            if early_stop:
                if self.early_stopping == True:
                    print(f'Early stopping at epoch {epoch+1}')
                    break
