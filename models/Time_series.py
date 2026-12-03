import torch
import torch.nn as nn
import torch.nn.functional as F
from models.mlp import MLP
from utils.predictors.loss import GSATLoss, ConnectLoss, L2Loss
from utils.predictors.loss import Poly1CrossEntropyLoss
from models.encoders.positional_enc import PositionalEncodingTF
from models.dualatten import SemanticTemporalHallucinationDetector
import json


def trajectory_preservation_loss(H_res, A, eta=0.1, eps=1e-6):
    dH = H_res[1:] - H_res[:-1]          # (T-1, B, N)
    A_step = A[1:]                       # (T-1, B, N, K)

    dH_target = dH.detach()
    var_delta = (A_step * dH_target.unsqueeze(-1)).sum(dim=2)
    var_delta = var_delta / (A_step.sum(dim=2) + eps)
    dH_hat = (A_step * var_delta.unsqueeze(2)).sum(dim=-1)

    amp_loss = (dH_target - dH_hat).pow(2).mean()
    dir_loss = F.relu(-dH_target * dH_hat).mean()
    return amp_loss , amp_loss, dir_loss# amp_loss + eta * dir_loss, amp_loss, dir_loss


class TimeHalu(nn.Module):
    def __init__(self, task, d_inp=128, embedding_dim=4096, traj_weight=0.05, traj_eta=0.2, num_channels=48):
        super(TimeHalu, self).__init__()
        
        self.d_inp = d_inp  #64 
        self.task = task
        self.embedding_dim = embedding_dim
        self.traj_weight = float(traj_weight)
        self.traj_eta = float(traj_eta)
        self.num_channels = num_channels

        self.clf_criterion = Poly1CrossEntropyLoss(
            num_classes = 2,
            epsilon = 1.0,
            weight = None,
            reduction = 'mean'# 'mean' and "sum"
        )
        self.mlp = nn.Sequential(
                nn.Linear(self.d_inp, self.d_inp),
                nn.ReLU(),
                nn.LayerNorm(self.d_inp),
                nn.Linear(self.d_inp, 2)
            )
        self.device = next(self.parameters()).device
       

       
        ###################### new module ###################### 
        
        self.sthd = SemanticTemporalHallucinationDetector(
            d_model=64, # self.d_inp,64is default.
            d_hidden=self.embedding_dim, #4096
            num_channels=self.num_channels,#48, #32 is defult, 64 is best
            num_classes=2,
            num_cross_heads=2,#2
            num_temporal_heads=8,
            max_time=36+self.d_inp, #36
            max_token=36+self.d_inp #100
        )
        

    






    def __loss__(self, Y=None, y_all=None, aux=None):
 
        # ================new loss================   
        
        ce_loss = self.clf_criterion(y_all, Y)
        if self.traj_weight > 0:
            traj_loss, amp_loss, dir_loss = trajectory_preservation_loss(
                aux["H_res"],
                aux["assignment"],
                eta=self.traj_eta,
            )
            loss = ce_loss + self.traj_weight * traj_loss
        else:
            traj_loss = ce_loss.new_tensor(0.0)
            amp_loss = ce_loss.new_tensor(0.0)
            dir_loss = ce_loss.new_tensor(0.0)
            loss = ce_loss
        return loss, ce_loss, traj_loss, amp_loss, dir_loss

    def forward(self, X, times, Y, embedding,captum_input = False):
        '''
        X:torch.Size([64, 32, 64])
        times:torch.Size([64, 32])
        Y:torch.Size([32])
        embedding:torch.Size([64, 32, 64, 4096])
        '''
    
        
        
        ########################### new module ###########################
      
        y_all, aux = self.sthd(X, E=embedding, return_aux=True) # [B, T, num_classes]




       
        # loss, pred_loss, mask_loss = self.__loss__(mask_prob, y_pred_masked, y_pred, Y, y_all)
        loss, ce_loss, traj_loss, amp_loss, dir_loss = self.__loss__(Y=Y, y_all=y_all, aux=aux)
        outputs = {
            "loss": loss,
            "ce_loss": ce_loss,
            "traj_loss": traj_loss,
            "traj_amp_loss": amp_loss,
            "traj_dir_loss": dir_loss,
            "y_all":y_all
        }

        return outputs
