import torch
import argparse

from net_loss import *
from network import *
from scripts.trainer import NetTrainer

torch.autograd.set_detect_anomaly(True)

def run_trainer():
    parser = argparse.ArgumentParser()

    parser.add_argument('-p', type=str, default='../data/mT-Net_processed', help='processed folder')
    parser.add_argument('-r', type=str, default='../data/mT-Net_results', help='results folder')
    parser.add_argument('-f', type=int, default=0, help='fold')
    parser.add_argument('-D', type=int, default=1, help='dataset ID')
    parser.add_argument('-t', type=str, default='Task01_MTNet', help='Task name for the dataset')
    parser.add_argument('-N', type=str, default='MTNet', help='Task network')
    parser.add_argument('-L', type=str, default='MTNetLoss', help='Train loss function')
    parser.add_argument('-ps', type=str, default='[128, 128, 96]', help='Train patch size')

    parser.add_argument('-d', type=str, default='0', help='device: cpu or 0, 1, 2, ...')
    parser.add_argument('-e', type=int, default=500, help='epoch number')
    parser.add_argument('-b', type=int, default=2, help='batch size')
    parser.add_argument('--c', action='store_true', help='continue train')
    parser.add_argument('--v', action='store_true', help='only validation if train finished')
    args = parser.parse_args()

    tr = NetTrainer(batch_size=args.b,
                    patch_size=eval(args.ps),
                    processed_folder=args.p,
                    dataset_id=args.D,
                    task_name=args.t,
                    net_class=eval(args.N),
                    loss_fn=eval(args.L),
                    result_folder=args.r,
                    fold=args.f,
                    go_on=args.c,
                    epochs=args.e,
                    device=args.d,
                    validation=args.v,
                    logger=print)
    tr.run()


if __name__ == '__main__':
    run_trainer()
