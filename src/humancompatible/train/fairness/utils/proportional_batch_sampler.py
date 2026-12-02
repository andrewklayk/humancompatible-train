import numpy as np
import torch
from torch.utils.data import Sampler
from typing import Iterable, Optional

from .balanced_batch_sampler import to_group_indices


class ProportionalBatchSampler(Sampler):
    """
    A Sampler that yields batches whose group composition matches the groups' proportions in the data
    (stratified sampling). With group sizes`size_g`, total`T`and batch size`B`, group`g`contributes
   `n_g ≈ B * size_g / T`samples to every batch: floors plus largest-remainder rounding so that`sum n_g = B`,
    and every group gets at least one sample (taken from the largest group) so none vanishes from a batch.
    Batches are shuffled, so samples of one group are NOT contiguous.

    Each epoch draws one permutation per group, so no sample repeats within an epoch; the number of batches
    is`min_g size_g // n_g`(about`T // B`).

    Rounding makes the batch slightly mis-represent groups; the`group_weights`property
    (`B * size_g / (T * n_g)`, close to 1) corrects for it when passed as the`weight`argument of a
    mean-reduced loss.

    :param group_onehot: Tensor of one-hot-encoded group memberships of shape`(N, S)`. Defaults to`None`.
    :type group_onehot: torch.Tensor
    :param group_indices: List of indices for each group. Defaults to`None`.
    :type group_indices: Iterable[Iterable[int]]
    :param batch_size: Number of samples per batch; must be at least the number of groups. Defaults to 1.
    :type batch_size: int
    :param generator: Optional ``torch.Generator`` for reproducible sampling; shuffles are drawn on its device.
    :type generator: torch.Generator
    """

    def __init__(
        self,
        group_onehot: Optional[torch.Tensor] = None,
        group_indices: Optional[Iterable[Iterable[int]]] = None,
        batch_size: int = 1,
        generator: Optional[torch.Generator] = None,
    ):
        self._group_indices = to_group_indices(group_onehot, group_indices)
        self._group_sizes = np.array([len(g) for g in self._group_indices])
        n_groups = len(self._group_sizes)
        if batch_size < n_groups:
            raise ValueError(
                f"Batch size ({batch_size}) must be at least the number of groups ({n_groups})."
            )
        self.batch_size = batch_size

        # largest-remainder rounding of the proportional shares
        share = batch_size * self._group_sizes / self._group_sizes.sum()
        n = np.floor(share).astype(int)
        n[np.argsort(n - share)[: batch_size - n.sum()]] += 1
        for g in np.flatnonzero(n == 0):
            n[np.argmax(n)] -= 1
            n[g] = 1
        self._n_per_group = n

        self.generator = generator
        self._device = generator.device if generator is not None else None

    def _randperm(self, size):
        return torch.randperm(size, generator=self.generator, device=self._device).tolist()

    def __iter__(self):
        perms = [self._randperm(size) for size in self._group_sizes]
        for b in range(len(self)):
            batch = [
                self._group_indices[g][i]
                for g, n in enumerate(self._n_per_group)
                for i in perms[g][b * n : (b + 1) * n]
            ]
            yield [batch[i] for i in self._randperm(len(batch))]

    def __len__(self):
        return int(min(self._group_sizes // self._n_per_group))

    @property
    def group_weights(self) -> torch.Tensor:
        """Per-group weight (true share / batch share) correcting the rounding in the batch composition."""
        share = self.batch_size * self._group_sizes / self._group_sizes.sum()
        return torch.tensor(share / self._n_per_group, dtype=torch.float32)
