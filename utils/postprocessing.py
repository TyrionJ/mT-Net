import numpy as np
from tqdm import tqdm
from skimage.measure import label
from utils.boundary_factory import get_dilation


def keep_only_largest_component(segmentation: np.ndarray, foreground_labels, background_label: int = 0):
    mask = np.zeros_like(segmentation, dtype=bool)
    for reg in foreground_labels:
        mask |= region_or_label_to_mask(segmentation, reg)
    mask_keep = remove_all_but_largest_component(mask)
    ret = np.copy(segmentation)
    ret[mask & ~mask_keep] = background_label
    return ret


def remove_all_but_largest_component(binary_image: np.ndarray, connectivity: int = None):
    filter_fn = lambda x, y: [i for i, j in zip(x, y) if j == max(y)]
    return generic_filter_components(binary_image, filter_fn, connectivity)


def generic_filter_components(binary_image: np.ndarray, filter_fn, connectivity: int = None):
    labeled_image, component_sizes = label_with_component_sizes(binary_image, connectivity)
    component_ids = list(component_sizes.keys())
    component_sizes = list(component_sizes.values())
    keep = filter_fn(component_ids, component_sizes)
    return np.in1d(labeled_image.ravel(), keep).reshape(labeled_image.shape)


def label_with_component_sizes(binary_image: np.ndarray, connectivity: int = None):
    if not binary_image.dtype == bool:
        print('Warning: it would be way faster if your binary image had dtype bool')
    labeled_image, num_components = label(binary_image, return_num=True, connectivity=connectivity)
    component_sizes = {i + 1: j for i, j in enumerate(np.bincount(labeled_image.ravel())[1:])}
    return labeled_image, component_sizes


def region_or_label_to_mask(segmentation: np.ndarray, region_or_label):
    if np.isscalar(region_or_label):
        return segmentation == region_or_label
    else:
        mask = np.zeros_like(segmentation, dtype=bool)
        for r in region_or_label:
            mask[segmentation == r] = True
    return mask


def adapt_LR(data: np.ndarray, desc=None):
    segm_data = np.zeros_like(data)
    ref = np.where(data == 103)[0]
    if len(ref) == 0:
        ref = np.where(data == 102)[0]
    if len(ref) == 0:
        ref = np.where(data == 104)[0]

    geo_cen_x = int(ref.mean())
    no_side = list(range(97, 110))
    adjoin = [55, 93, 95, 56, 94, 96]
    fake_bg = [91, 92, 100]
    choroid_plexus = [53, 54]

    for i in fake_bg:
        segm_data[data == i] = i

    need_combine = []
    for old_label in tqdm(range(1, 116), desc=desc + '[1/2]', disable=not desc):
        if old_label in [0, 100]:
            continue
        mask = np.zeros_like(data, dtype=bool)
        mask[data == old_label] = 1

        if old_label in adjoin:
            segm_data[mask == 1] = old_label
            if old_label % 2 == 1:
                mask[:geo_cen_x] = 0
            else:
                mask[geo_cen_x:] = 0

        labeled_img, labeled_sizes = label_with_component_sizes(mask, connectivity=1)
        LR_flag = 1 if old_label < 110 else 0
        sorted_sizes = sorted(labeled_sizes.items(), key=lambda item: item[1], reverse=True)

        for lbl, count in sorted_sizes:
            new_label = old_label
            if old_label not in no_side:
                obj_cen_x = np.where(labeled_img == lbl)[0].mean()
                if old_label % 2 == LR_flag and obj_cen_x >= geo_cen_x:
                    new_label = old_label + 1
                elif old_label % 2 == LR_flag ^ 1 and obj_cen_x <= geo_cen_x:
                    new_label = old_label - 1
            if new_label not in choroid_plexus and len(sorted_sizes) > 1:
                need_combine.append(new_label)
            segm_data[labeled_img == lbl] = new_label

        if old_label in adjoin[:3]:
            new_label = old_label
            mask = np.zeros_like(segm_data, dtype=bool)
            pos = np.where(segm_data == new_label)
            if len(pos[0]) == 0:
                new_label = old_label + 1
                pos = np.where(segm_data == new_label)
            mask[pos] = 1
            dilation_surf = get_dilation(mask) - mask
            segm_data[np.where((dilation_surf == 1) & (segm_data == 0))] = new_label

    for old_label in tqdm(set(need_combine), desc=desc + '[2/2]', disable=not desc):
        mask = np.zeros_like(data, dtype=bool)
        mask[segm_data == old_label] = 1
        labeled_img, labeled_sizes = label_with_component_sizes(mask, connectivity=1)

        if len(labeled_sizes) > 1:
            sorted_sizes = sorted(labeled_sizes.items(), key=lambda item: item[1], reverse=True)
            for lbl, count in sorted_sizes[1:]:
                mask = np.zeros_like(segm_data, dtype=bool)
                mask[labeled_img == lbl] = 1
                dilation_surf = get_dilation(mask) - mask
                dilation_labels = segm_data[dilation_surf == 1]
                unique_elements, indices = np.unique(dilation_labels, return_inverse=True)
                frequencies = np.bincount(indices)
                if len(set(unique_elements).union(set(fake_bg))) > len(fake_bg):
                    zip_ef = [[e, f] for e, f in zip(unique_elements, frequencies) if e not in fake_bg]
                else:
                    zip_ef = [[e, f] for e, f in zip(unique_elements, frequencies)]
                sorted_frq = sorted(zip_ef, key=lambda item: item[1], reverse=True)
                segm_data[labeled_img == lbl] = sorted_frq[0][0]

    return segm_data
