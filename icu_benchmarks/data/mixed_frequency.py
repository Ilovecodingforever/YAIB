"""Small mixed-frequency dataset helpers for prediction experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset, Sampler

from icu_benchmarks.data.constants import DataSegment, DataSplit
from icu_benchmarks.data.loader import PredictionPolarsDataset


@dataclass
class MixedFrequencyData:
    """Preprocessed views keyed by split and frequency name."""

    views: dict[str, dict[str, dict]]
    test_frequency: str = "15min"

    @property
    def train(self) -> dict[str, dict]:
        return self.views[DataSplit.train]

    @property
    def val(self) -> dict[str, dict]:
        return self.views[DataSplit.val]

    @property
    def test(self) -> dict[str, dict]:
        return self.views[DataSplit.test]


class MixedFrequencyDataset(Dataset):
    """Expose one padded representation for each sampler-provided pair."""

    def __init__(self, datasets: dict[str, PredictionPolarsDataset]):
        if not datasets:
            raise ValueError("At least one frequency dataset is required.")
        self.datasets = dict(datasets)
        self.frequencies = tuple(datasets)
        self.name = "mixed-frequency"
        first = datasets[self.frequencies[0]]
        self._stay_order = list(first._stay_order)
        self.maxlen = max(dataset.maxlen for dataset in datasets.values())
        self._feature_names = first.get_feature_names()
        for frequency, dataset in datasets.items():
            if dataset.get_feature_names() != self._feature_names:
                raise ValueError(f"Feature schema differs for mixed-frequency view {frequency!r}.")
            if list(dataset._stay_order) != self._stay_order:
                raise ValueError(f"Stay ordering differs for mixed-frequency view {frequency!r}.")
        self._epoch = 0
        self._balance: list[float] | None = None

    def __len__(self) -> int:
        return len(self._stay_order)

    def get_feature_names(self) -> list[str]:
        return list(self._feature_names)

    def get_balance(self) -> list:
        # Each patient has one label; frequency views must not duplicate class counts.
        if self._balance is None:
            balances = {frequency: self.datasets[frequency].get_balance() for frequency in self.frequencies}
            reference_frequency = self.frequencies[0]
            reference_balance = balances[reference_frequency]
            for frequency, balance in balances.items():
                try:
                    np.testing.assert_allclose(balance, reference_balance, rtol=1e-12, atol=1e-12)
                except AssertionError as error:
                    raise ValueError(
                        "Mixed-frequency class weights differ: "
                        f"{reference_frequency}={reference_balance}, {frequency}={balance}"
                    ) from error
            self._balance = list(reference_balance)
        return list(self._balance)

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def _pad(self, data: Tensor, labels: Tensor, mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if isinstance(data, (list, tuple)):
            values, observed_mask, elapsed_time, static, sequence_mask = data
            length_diff = self.maxlen - values.shape[0]
            if length_diff > 0:
                values = torch.cat([values, values.new_zeros((length_diff, values.shape[1]))], dim=0)
                observed_mask = torch.cat(
                    [observed_mask, observed_mask.new_zeros((length_diff, observed_mask.shape[1]))], dim=0
                )
                elapsed_time = torch.cat(
                    [elapsed_time, elapsed_time.new_zeros((length_diff, elapsed_time.shape[1]))], dim=0
                )
                sequence_mask = torch.cat(
                    [sequence_mask, torch.zeros(length_diff, dtype=sequence_mask.dtype)], dim=0
                )
                labels = torch.cat(
                    [labels, labels.new_full((length_diff, *labels.shape[1:]), -1)], dim=0
                )
                mask = torch.cat([mask, torch.zeros(length_diff, dtype=mask.dtype)], dim=0)
                data = [values, observed_mask, elapsed_time, static, sequence_mask]
            return data, labels, mask
        length_diff = self.maxlen - data.shape[0]
        if length_diff <= 0:
            return data, labels, mask
        data = torch.cat([data, data.new_zeros((length_diff, data.shape[1]))], dim=0)
        labels = torch.cat([labels, labels.new_zeros((length_diff, *labels.shape[1:]))], dim=0)
        mask = torch.cat([mask, torch.zeros(length_diff, dtype=mask.dtype)], dim=0)
        return data, labels, mask

    def __getitem__(self, index: tuple[int, int] | int) -> tuple[Tensor, Tensor, Tensor]:
        if isinstance(index, tuple):
            patient_index, frequency_index = index
        else:
            patient_index, frequency_index = index, 0
        frequency = self.frequencies[frequency_index]
        return self._pad(*self.datasets[frequency][patient_index])


class MixedFrequencyPairSampler(Sampler[tuple[int, int]]):
    """Generate shuffled ``(patient_index, frequency_index)`` pairs per epoch."""

    def __init__(self, dataset: MixedFrequencyDataset, seed: int, *, shuffle: bool = True):
        self.dataset = dataset
        self.seed = int(seed)
        self.shuffle = shuffle
        self.epoch = 0
        self.epoch_seeds: list[int] = []

    def __len__(self) -> int:
        return len(self.dataset)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[tuple[int, int]]:
        epoch = self.epoch
        self.epoch += 1
        epoch_seed = self.seed + epoch * 1_000_003
        self.epoch_seeds.append(epoch_seed)
        self.dataset.set_epoch(epoch)
        generator = torch.Generator().manual_seed(epoch_seed)
        patient_indices = torch.randperm(len(self.dataset), generator=generator) if self.shuffle else torch.arange(len(self.dataset))
        frequency_indices = torch.randint(
            low=0,
            high=len(self.dataset.frequencies),
            size=(len(self.dataset),),
            generator=generator,
        )
        return iter((int(patient), int(frequency_indices[patient])) for patient in patient_indices)


class MixedFrequencyValidationSampler(Sampler[tuple[int, int]]):
    """Deterministically emit both frequency views for every patient."""

    def __init__(self, dataset: MixedFrequencyDataset):
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset) * len(self.dataset.frequencies)

    def __iter__(self) -> Iterator[tuple[int, int]]:
        return iter(
            (patient_index, frequency_index)
            for patient_index in range(len(self.dataset))
            for frequency_index in range(len(self.dataset.frequencies))
        )
