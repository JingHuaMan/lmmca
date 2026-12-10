import json
from pathlib import Path
import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset

class VideoDataset(Dataset):

    def __init__(self, root, augment=False):
        self.paths = sorted(Path(root).glob('*/video.nii.gz'))
        self.augment = augment
        if not self.paths:
            raise ValueError('No */video.nii.gz found in ' + str(root))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        image = nib.as_closest_canonical(nib.load(str(path)))
        array = np.asarray(image.get_fdata(dtype=np.float32))
        if array.ndim != 4 or not np.isfinite(array).all():
            raise ValueError('Expected finite X,Y,Z,T NIfTI: ' + str(path))
        if array.min() < 0 or array.max() > 1.00001:
            raise ValueError('Preprocess image intensities into [0,1]: ' + str(path))
        video = torch.from_numpy(array.transpose(3, 2, 1, 0).copy()).unsqueeze(1)
        info = json.loads(path.with_name('info.json').read_text())
        first, last = (int(info['n_first_frame']), int(info['n_last_frame']))
        if not 0 <= first < last < len(video):
            raise ValueError('Require 0 <= n_first_frame < n_last_frame < T')
        if self.augment:
            shift_y, shift_x = (int(torch.randint(-2, 3, ()).item()), int(torch.randint(-2, 3, ()).item()))
            video = torch.roll(video, (shift_y, shift_x), (-2, -1))
            if shift_y > 0:
                video[..., :shift_y, :] = 0
            if shift_y < 0:
                video[..., shift_y:, :] = 0
            if shift_x > 0:
                video[..., :shift_x] = 0
            if shift_x < 0:
                video[..., shift_x:] = 0
            angle = (torch.rand(()) * 2 - 1) * torch.pi / 180
            c, s = (torch.cos(angle).item(), torch.sin(angle).item())
            theta = video.new_tensor([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0]]).unsqueeze(0).expand(len(video), -1, -1)
            grid = torch.nn.functional.affine_grid(theta, video.shape, align_corners=False)
            video = torch.nn.functional.grid_sample(video, grid, align_corners=False)
        return {'video': video, 'first_frame': video[first], 'last_frame': video[last], 'n_first_frame': first, 'n_last_frame': last, 'video_path': str(path)}
