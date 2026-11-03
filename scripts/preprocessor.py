import os
import shutil
import numpy as np
import nibabel as nb
from os.path import join, isdir, exists
from sklearn.model_selection import KFold

from utils.normalization import ForeNormalization
from utils.waiting_process import waiting_proc, mp
from utils.resampling import resize_seg, resize_img, compute_new_shape
from utils.folder_file_operator import maybe_mkdir, load_json, save_json, save_pickle
from utils.helpers import say_hi

num_foreground_voxels = 10e7
rst = np.random.RandomState(123456)


class Processor:
    def __init__(self, dataset_id, raw_folder, processed_folder, logger=None):
        self.dataset_name = self.get_dataset_name(dataset_id, raw_folder)
        self.raw_dataset = join(raw_folder, self.dataset_name)
        self.processed_dataset = join(processed_folder, self.dataset_name)

        dataset = load_json(join(self.raw_dataset, 'dataset.json'))
        self.modalities = dataset['modalities']
        self.labels = list(dataset['labels'].values())
        self.labels.remove(0)
        maybe_mkdir(self.processed_dataset)
        self.logger = logger or print
        say_hi(self.logger)

    @staticmethod
    def get_dataset_name(dataset_id, raw_folder):
        assert isdir(raw_folder), "The requested raw data folder could not be found"
        for dataset in os.listdir(raw_folder):
            if f'{dataset_id:03d}' in dataset:
                return dataset
        raise f'The requested dataset {dataset_id} could not be found in sab_raw'

    @staticmethod
    def analysis_case(img_folder, lbl_folder, img_key, num_samples, modalities):
        lbl_nii = nb.load(join(lbl_folder, f'{img_key}.nii.gz'))
        lbl_data = lbl_nii.get_fdata()

        modal_fore_pixels = {}
        for m in modalities:
            m_data = nb.load(join(img_folder, f'{img_key}_{int(m):04d}.nii.gz')).get_fdata()
            modal_fore_pixels[m] = rst.choice(m_data[lbl_data[:, :, :, 0] > 0], num_samples, replace=True)

        spacing = np.array([abs(lbl_nii.affine[i][i]) for i in range(3)])
        return spacing, modal_fore_pixels

    @staticmethod
    def sample_foreground_locations(seg: np.ndarray, classes):
        num_samples = 10000
        min_percent_coverage = 0.01

        class_locs = {}
        for c in classes:
            k = c if not isinstance(c, list) else tuple(c)
            if isinstance(c, (tuple, list)):
                mask = seg == c[0]
                for cc in c[1:]:
                    mask = mask | (seg == cc)
                all_locs = np.argwhere(mask)
            else:
                all_locs = np.argwhere(seg == c)
            if len(all_locs) == 0:
                class_locs[k] = []
                continue
            target_num_samples = min(num_samples, len(all_locs))
            target_num_samples = max(target_num_samples, int(np.ceil(len(all_locs) * min_percent_coverage)))

            selected = all_locs[rst.choice(len(all_locs), target_num_samples, replace=False)]
            class_locs[k] = selected
        return class_locs

    def extract_dactylogram(self, img_keys):
        self.logger(' Processing dactylogram ...')
        dtg_file = join(self.processed_dataset, 'dactylogram.json')
        if exists(dtg_file):
            return load_json(dtg_file)

        img_folder = join(self.raw_dataset, 'imagesTr')
        lbl_folder = join(self.raw_dataset, 'labelsTr')
        voxels_per_case = int(num_foreground_voxels // len(img_keys))

        rs = []
        with mp.get_context('spawn').Pool(12) as p:
            for img_key in img_keys:
                rs.append(p.starmap_async(self.analysis_case,
                                          ((img_folder, lbl_folder, img_key, voxels_per_case, self.modalities),)
                                          ))
            waiting_proc(rs, p, '  State')

        results = [r.get()[0] for r in rs]
        spacings = [r[0] for r in results]

        dtg_obj = {
            'spacing': [float(f'{i:03f}') for i in list(np.median(spacings, axis=0))],
            'foreground_properties': {}
        }
        for m in self.modalities:
            foregrounds = np.concatenate([r[1][m] for r in results])
            dtg_obj['foreground_properties'][m] = {
                'mean': float(np.mean(foregrounds)),
                'std': float(np.std(foregrounds)),
                'percentile_99_5': float(np.percentile(foregrounds, 99.5)),
                'percentile_00_5': float(np.percentile(foregrounds, 0.5)),
            }
        save_json(dtg_obj, dtg_file)

        return dtg_obj

    @staticmethod
    def run_case(img_data, lbl_data, spacing, ori_spacing):
        if spacing == ori_spacing:
            return img_data, lbl_data

        ori_shape = list(img_data.shape[1:])
        new_shape = compute_new_shape(ori_shape, ori_spacing, spacing)

        modal_num = img_data.shape[0]
        mew_data = np.zeros([modal_num, ] + new_shape)
        for n in range(modal_num):
            mew_data[n] = resize_img(img_data[n], new_shape)

        mew_label = None
        if lbl_data is not None:
            label_num = lbl_data.shape[0]
            mew_label = np.zeros([label_num, ] + new_shape)
            for n in range(label_num):
                mew_label[n] = resize_seg(lbl_data[n], new_shape)

        return mew_data, mew_label

    def process_save_one(self, img_folder, lbl_folder, dtg, img_key):
        lbl_nii = nb.load(join(lbl_folder, f'{img_key}.nii.gz'))
        lbl_data = lbl_nii.get_fdata()
        lbl_data = np.transpose(lbl_data, [3, 0, 1, 2])

        ori_spacing = [abs(lbl_nii.affine[i][i]) for i in range(3)]
        ori_shape = lbl_data.shape[1:]

        img_data = []
        for m in self.modalities:
            m_data = nb.load(join(img_folder, f'{img_key}_{int(m):04d}.nii.gz')).get_fdata()
            img_data.append(ForeNormalization.run(m_data, dtg['foreground_properties'][m]))
        img_data = np.array(img_data)
        img_data, lbl_data = self.run_case(img_data, lbl_data, dtg['spacing'], ori_spacing)
        assert img_data.shape[1:] == lbl_data.shape[1:], 'The shape of seg_data and lbl_data should be same.'

        to_fdr = join(self.processed_dataset, 'data')
        maybe_mkdir(to_fdr)

        np.save(join(to_fdr, f'{img_key}_dat.npy'), img_data.astype(np.float32))
        np.save(join(to_fdr, f'{img_key}_lbl.npy'), lbl_data.astype(np.uint8))
        save_pickle({
            'ori_shape': ori_shape, 'ori_spacing': ori_spacing, 'affine': lbl_nii.affine,
            'class_locs': self.sample_foreground_locations(lbl_data[0], self.labels)
        }, join(to_fdr, f'{img_key}.pkl'))

    def split_dataset(self, img_keys):
        self.logger(' Splitting dataset ...')
        if not exists(join(self.processed_dataset, 'splits.json')):
            splits = []
            k_fold = KFold(n_splits=5, shuffle=True, random_state=20184)
            for i, (train_idx, test_idx) in enumerate(k_fold.split(img_keys)):
                train_keys = np.array(img_keys)[train_idx]
                test_keys = np.array(img_keys)[test_idx]
                splits.append({
                    'train': list(train_keys),
                    'val': list(test_keys)
                })
            save_json(splits, join(self.processed_dataset, 'splits.json'))

    def process_data(self, dtg, img_keys):
        self.logger(' Processing data ...')
        img_folder = join(self.raw_dataset, 'imagesTr')
        lbl_folder = join(self.raw_dataset, 'labelsTr')
        maybe_mkdir(join(self.processed_dataset, 'data'))
        r = []
        with mp.get_context('spawn').Pool(12) as p:
            for img_key in img_keys:
                r.append(p.starmap_async(self.process_save_one, ((img_folder, lbl_folder, dtg, img_key),)))
            waiting_proc(r, p,  '  State')

    def run(self):
        self.logger(f'Preprocessing dataset {self.dataset_name} ...')
        img_keys = [i[:-7] for i in sorted(os.listdir(join(self.raw_dataset, 'labelsTr'))) if i.endswith('.nii.gz')]
        img_keys = sorted(img_keys)

        dtg = self.extract_dactylogram(img_keys)
        self.process_data(dtg, img_keys)
        self.split_dataset(img_keys)
        shutil.copy(join(self.raw_dataset, 'dataset.json'), join(self.processed_dataset, 'dataset.json'))
        print('\nDactylogram:')
        print(dtg)
