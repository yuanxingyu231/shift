import pickle

import numpy as np
from torch.utils.data import Dataset


class CustomFeeder(Dataset):
    """Feeder for the patient-level left/right five-fold dataset."""

    def __init__(
        self,
        data_path,
        label_path,
        sample_step=10,
        target_frame=800,
        exclude_joints=None,
        use_mmap=True,
    ):
        self.data = np.load(data_path, mmap_mode='r' if use_mmap else None)
        with open(label_path, 'rb') as f:
            label_payload = pickle.load(f)

        if not isinstance(label_payload, (tuple, list)) or len(label_payload) < 2:
            raise ValueError('label pickle must contain at least (sample_names, labels)')
        self.sample_name = list(label_payload[0])
        self.label = np.asarray(label_payload[1], dtype=np.int64)
        if len(label_payload) >= 3:
            self.sample_length = np.asarray(label_payload[2], dtype=np.int64)
        else:
            self.sample_length = np.full(len(self.label), self.data.shape[2], dtype=np.int64)

        if self.data.ndim != 5:
            raise ValueError(f'expected [N,C,T,V,M], got {self.data.shape}')
        if not (len(self.data) == len(self.label) == len(self.sample_name) == len(self.sample_length)):
            raise ValueError('data, labels, sample names and sample lengths have different sizes')
        if len(self.label) == 0:
            raise ValueError('dataset is empty')
        if np.any(self.label < 0):
            raise ValueError(f'labels must be non-negative, got {np.unique(self.label).tolist()}')
        if np.any(self.sample_length <= 0):
            raise ValueError('sample lengths must be positive')

        excluded = set(exclude_joints or [])
        invalid_joints = excluded.difference(range(self.data.shape[3]))
        if invalid_joints:
            raise ValueError(f'excluded joints are out of range: {sorted(invalid_joints)}')
        self.keep_joints = [joint for joint in range(self.data.shape[3]) if joint not in excluded]
        if not self.keep_joints:
            raise ValueError('exclude_joints cannot remove every joint')
        self.sample_step = int(sample_step)
        self.target_frame = int(target_frame)
        if self.sample_step <= 0 or self.target_frame <= 0:
            raise ValueError('sample_step and target_frame must be positive')

    @property
    def num_point(self):
        return len(self.keep_joints)

    @property
    def in_channels(self):
        return self.data.shape[1]

    @property
    def num_person(self):
        return self.data.shape[4]

    def __len__(self):
        return len(self.label)

    def __getitem__(self, index):
        real_length = int(np.clip(self.sample_length[index], 1, self.data.shape[2]))
        frame_indices = np.arange(0, real_length, self.sample_step)[:self.target_frame]
        sample = np.asarray(
            self.data[index][:, frame_indices, :, :][:, :, self.keep_joints, :],
            dtype=np.float32,
        )
        if sample.shape[1] < self.target_frame:
            output = np.zeros(
                (sample.shape[0], self.target_frame, sample.shape[2], sample.shape[3]),
                dtype=np.float32,
            )
            output[:, :sample.shape[1]] = sample
            sample = output
        return sample, int(self.label[index]), index

    def top_k(self, score, top_k):
        rank = score.argsort(axis=1)
        hits = [label in rank[i, -top_k:] for i, label in enumerate(self.label)]
        return float(np.mean(hits))
