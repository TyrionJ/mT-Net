import os
import torch
import numpy as np
import nibabel as nb
from tqdm import tqdm
from typing import Any
from os.path import join, isdir, isfile, exists

from scripts.preprocessor import Processor
from utils.postprocessing import adapt_LR
from utils.helpers import say_hi, empty_cache
from utils.normalization import ForeNormalization
from utils.folder_file_operator import maybe_mkdir, load_json
from utils.data_process_utils import logics_to_segmentation, get_sliding_window_slicers, mirror_and_predict


class Predictor:
    in_chns = out_chns = dtg = patch_size = network = modalities = None

    def __init__(self, dataset_id, results_folder, task_name, net_class, folds,
                 input_folder, output_folder, device, mirror=False, dtg=None, clear=False, logger=None):
        self.dataset_name: str = self.get_dataset_name(dataset_id, results_folder)
        self.result_task_folder: str = join(results_folder, self.dataset_name, task_name)
        self.input_folder = input_folder
        self.output_folder = output_folder
        self.net_class = net_class
        self.device = device \
            if isinstance(device, torch.device) \
            else torch.device('cpu') if device == 'cpu' \
            else torch.device(f'cuda:{device}')
        self.logger = logger or print
        self.use_model = 'model_best.pt'
        if folds == 'all':
            self.use_folds = [i for i in os.listdir(self.result_task_folder) if i.startswith('fold_')
                              and isfile(join(self.result_task_folder, i, self.use_model))]
        else:
            self.use_folds = [f'fold_{f}' for f in folds.split(',')]
        self.use_folds = sorted(self.use_folds)

        self.use_mirroring = mirror
        self.tile_step_size = 0.4
        self.dtg = dtg
        self.clear = clear
        self.no_need_file = join(self.output_folder, 'no_needs.txt')

        if output_folder:
            maybe_mkdir(output_folder)

    def load_model_info(self):
        info = load_json(join(self.result_task_folder, 'model_info.json'))
        self.in_chns = info['in_chns']
        self.out_chns = info['out_chns']
        self.patch_size = info['patch_size']
        self.dtg = info['dactylogram'] if self.dtg is None else load_json(self.dtg)
        self.modalities = list(self.dtg['foreground_properties'].keys())
        self.network = self.net_class(self.in_chns, self.out_chns)

    @staticmethod
    def get_dataset_name(dataset_id, results_folder):
        assert isdir(results_folder), "The requested results folder could not be found"
        for dataset in os.listdir(results_folder):
            if f'{dataset_id:03d}' in dataset:
                return dataset
        err = f'The requested dataset {dataset_id} could not be found in {results_folder}'
        raise err

    def processed_generator(self):
        img_keys = sorted(list(set([i[:-12] for i in os.listdir(self.input_folder) if i.endswith('.nii.gz')])))
        self.logger(f'There are {len(img_keys)} case(s) to predict:\n')

        for img_key in img_keys:
            to_file = join(self.output_folder, f'{img_key}.nii.gz')
            if os.path.exists(to_file) and not self.clear:
                yield None, None, img_key

            else:
                img_data, ori_spacing, ori_shape, affine = [], None, None, None
                for m in self.modalities:
                    m_nii = nb.load(join(self.input_folder, f'{img_key}_{int(m):04d}.nii.gz'))
                    affine = m_nii.affine
                    ori_spacing = [abs(m_nii.affine[i][i]) for i in range(3)]
                    m_data = m_nii.get_fdata()
                    ori_shape = m_data.shape
                    img_data.append(ForeNormalization.run(m_data, self.dtg['foreground_properties'][m]))
                img_data = np.array(img_data)
                pro_data, _ = Processor.run_case(img_data, None, self.dtg['spacing'], ori_spacing)

                yield torch.from_numpy(pro_data).float(), (ori_shape, ori_spacing, affine), img_key

    def logics_from_preprocessed(self, data):
        slicers = get_sliding_window_slicers(self.patch_size, data.shape[1:], self.tile_step_size)
        ultimate_prediction: Any = None
        with torch.no_grad():
            for fold in sorted(self.use_folds):
                model_state = torch.load(join(self.result_task_folder, fold, self.use_model), map_location='cpu')
                self.network.load_state_dict(model_state)
                self.network.to(self.device)

                predicted_logics = torch.zeros((self.out_chns, *data.shape[1:]), dtype=torch.float32, device=self.device)
                n_predictions = torch.zeros(data.shape[1:], dtype=torch.short, device=self.device)
                with torch.no_grad():
                    for sli in tqdm(slicers, desc=f'  In {fold}'):
                        workon = data[sli].to(self.device)[None]
                        prediction = mirror_and_predict(self.network, workon) if self.use_mirroring else self.network(workon)
                        predicted_logics[sli] += prediction[0]
                        n_predictions[sli[1:]] += 1
                        empty_cache(self.device)
                predicted_logics /= n_predictions

                if ultimate_prediction is None:
                    ultimate_prediction = predicted_logics
                else:
                    ultimate_prediction += predicted_logics

        return ultimate_prediction / len(self.use_folds)

    def write_no_needs(self, img_key):
        with open(self.no_need_file, 'a') as f:
            f.write(img_key + ';')

    def is_need(self, img_key):
        if not exists(join(self.no_need_file)):
            return True
        with open(self.no_need_file, 'r') as f:
            no_needs = f.readline()
        return img_key not in no_needs

    def run(self):
        say_hi(self.logger)

        self.logger(f'Axis mirror: {self.use_mirroring}')
        self.logger(f'Use fold(s): {self.use_folds}')
        self.logger(f'Model: {self.use_model}')
        self.load_model_info()

        for data, meta_info, img_key in self.processed_generator():
            self.logger(f'Predicting {img_key}:')
            to_file = join(self.output_folder, f'{img_key}.nii.gz')

            if os.path.exists(to_file) and not self.clear:
                self.logger('  Done Skip\n')
                continue
            elif self.is_need(img_key) or self.clear:
                self.write_no_needs(img_key)
            else:
                self.logger('  Progress Skip\n')
                continue

            self.logger(f'  Data shape: {list(meta_info[0])}, Input shape: {[2,] + self.patch_size}')
            logics = self.logics_from_preprocessed(data)

            segm = logics_to_segmentation(logics, meta_info[0], filter_labels=[100])
            segm = adapt_LR(segm, '  Post')
            nb.Nifti1Image(segm.astype(np.uint8), meta_info[2]).to_filename(to_file)

            self.logger(f'done with {img_key}\n')
            empty_cache(self.device)
