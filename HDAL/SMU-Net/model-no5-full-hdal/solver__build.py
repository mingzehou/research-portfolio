#!/usr/bin/env python3
                 
import torch
from torch.optim import lr_scheduler

def make_optimizer_double(config, model1, model2):
    lr = float(config['lr'])
    print('initial learning rate is ', lr)
    optimizer = torch.optim.Adam([
    {'params': model1.parameters()},
    {'params': model2.parameters()}], lr=lr, weight_decay=float(config['weight_decay']))
    scheduler = PolyLR(optimizer, max_epoch=int(config['epochs']), power=float(config['power']))

    return optimizer, scheduler


class PolyLR(lr_scheduler._LRScheduler):

    def __init__(self, optimizer, max_epoch, power=0.9, last_epoch=-1):
        self.max_epoch = max_epoch
        self.power = power
        super(PolyLR, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        return [base_lr * (1 - self.last_epoch / self.max_epoch) ** self.power
                for base_lr in self.base_lrs]
