import argparse

from network import *
from scripts.predictor import Predictor

def run_predict():
    parser = argparse.ArgumentParser()

    parser.add_argument('-i', type=str, default='../data/mT-Net_raw/Dataset001_QSMT1/imagesTs', help='Input folder with images to predict (.nii.gz)')
    parser.add_argument('-o', type=str, default='../data/mT-Net_raw/Dataset001_QSMT1/predTs', help='Prediction to store')
    parser.add_argument('-r', type=str, default='../data/mT-Net_results', help='Task results folder')
    parser.add_argument('-f', type=str, default='all', help='Used folds')
    parser.add_argument('-dtg', type=str, default=None, help='dtg file')
    parser.add_argument('-m', type=int, default=1, help='Prediction with axis mirrors')
    parser.add_argument('-d', type=str, default='0', help='device: cpu or 0, 1, 2, ...')
    parser.add_argument('-D', type=int, default=1, help='dataset ID')
    parser.add_argument('-N', type=str, default='MTNet', help='Task network')
    parser.add_argument('-t', type=str, default='Task01_MTNet', help='Task name for the dataset')
    parser.add_argument('--c', action='store_true', help='Clear predicted')
    args = parser.parse_args()

    Predictor(dataset_id=args.D, results_folder=args.r, task_name=args.t, net_class=eval(args.N), folds=args.f,
              input_folder=args.i, output_folder=args.o, device=args.d, mirror=bool(args.m), dtg=args.dtg, clear=args.c).run()


if __name__ == '__main__':
    run_predict()
