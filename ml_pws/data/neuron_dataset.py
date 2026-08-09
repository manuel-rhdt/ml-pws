from typing import overload

import numpy as np
import scipy.io
import torch
from torch.utils.data import Dataset


SECONDS_PER_UNIT = 1e-4  # 0.1 ms per time unit in the dataset
BIN_WIDTH = 100  # we choose 10 millisecond time discretization (in 0.1 ms units)

# training interval parameters
INTERVAL_LENGTH = int(4 / SECONDS_PER_UNIT)
INTERVAL_OVERLAP = INTERVAL_LENGTH // 2

# Fraction of the training region held out for model selection; see
# split_heldout_validation. Shared so the trainer and the analysis scripts
# cannot disagree about how much data a run was actually trained on.
DEFAULT_VAL_FRACTION = 0.15


class NeuronDataSet(Dataset):
    def __init__(self, data, neurons=[0], intervals=None, delta_t=BIN_WIDTH):
        """
        Args:
            data: Pre-loaded .mat file data (dict from scipy.io.loadmat)
            neurons: List of neuron indices to include
            intervals: Time intervals to use, or None to use repetition intervals
            delta_t: Time bin width
        """
        super().__init__()
        self.data = data
        self.neurons = neurons
        if intervals is None:
            self.intervals = np.stack(
                (self.data["rep_begin_time"], self.data["rep_end_time"]), axis=-1
            )
        else:
            self.intervals = np.array(intervals).reshape((-1, 2))
        self.delta_t = delta_t
        self.stimulus_std = float(np.std(self.data["stim"]))

    def __len__(self):
        return self.intervals.shape[0]

    def __getitem__(self, index):
        t1, t2 = self.intervals[index]
        return self.time_discretized_spikes(t1, t2)

    def time_discretized_spikes(self, t_start, t_end):
        grid = np.arange(t_start, t_end, self.delta_t)

        peak_times = self.data["peak_times"]
        idx = np.searchsorted(peak_times[1:-2], grid)
        stimulus = (
            torch.tensor(self.data["stim"][idx], dtype=torch.float32)
            / self.stimulus_std
        )

        spikes_binned = []
        for n in self.neurons:
            spike_times = self.data["SpikeTimes"][n]
            hist, _ = np.histogram(spike_times, bins=np.concat([grid, [t_end]]))
            spikes_binned.append(torch.tensor(hist, dtype=torch.uint8))

        t_seconds = torch.tensor(
            (grid - t_start) * SECONDS_PER_UNIT, dtype=torch.float32
        )
        return (
            t_seconds,
            stimulus,
            torch.stack(spikes_binned, dim=0),  # (neuron, time)
        )


def collate_time_series(batch):
    """Collate function for batching NeuronDataSet samples.

    Truncates to the minimum sequence length and stacks batch-first:
        t: (batch_size, time)
        s: (batch_size, time)
        x: (batch_size, neuron, time)
    """
    t_batch, s_batch, x_batch = zip(*batch)

    min_len = min(s.shape[0] for s in s_batch)

    t_truncated = torch.stack([t[:min_len] for t in t_batch])
    s_truncated = torch.stack([s[:min_len] for s in s_batch])
    x_truncated = torch.stack([x[..., :min_len] for x in x_batch])

    return t_truncated, s_truncated, x_truncated


def partition(x1, x2, length, overlap=0):
    """
    Splits the interval [x1, x2] into subintervals of length `length` with configurable overlap between the intervals.

    Returns `floor((x2 - x1 - overlap) / (length - overlap))` intervals
    """
    if x1 >= x2:
        raise ValueError("x1 must be less than x2.")
    if length <= 0:
        raise ValueError("length must be a positive number.")
    if overlap < 0 or overlap >= length:
        raise ValueError("overlap must be in range [0, length).")

    step = length - overlap
    num_intervals = int((x2 - x1 - overlap) // step)

    start_points = np.arange(num_intervals) * step + x1
    end_points = start_points + length

    intervals = np.column_stack((start_points, end_points))

    return intervals


def split_heldout_validation(dataset, fraction):
    """Split off a contiguous time block at the end of ``dataset`` for validation.

    Model selection needs a validation set of *novel* stimulus. The repetition
    intervals are unsuitable for that: they are 136 repeats of the same ~30 s
    stimulus, so they carry only ~3000 bins of unique stimulus. The PWS set is
    unsuitable for a different reason — it is the data the reported MI estimate
    is computed on, so selecting against it would bias that estimate upward.
    This carves the held-out block out of the training region instead.

    The split is by time, not at random: training intervals overlap (see
    ``INTERVAL_OVERLAP``), so a random split would put samples shared by two
    neighbouring intervals on both sides. Requiring ``end <= threshold`` for
    train and ``start >= threshold`` for validation makes the two disjoint,
    exactly as ``pws_cutoff`` already does for the PWS set.

    Args:
        dataset: ``NeuronDataSet`` whose intervals are split.
        fraction: Approximate fraction of intervals to hold out. ``<= 0``
            returns ``(dataset, None)`` so callers can opt out.

    Returns:
        tuple: ``(train_dataset, heldout_dataset)``
    """
    if fraction <= 0.0:
        return dataset, None
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must be in range (0, 1).")

    starts = np.sort(dataset.intervals[:, 0])
    threshold = starts[int(round((1.0 - fraction) * len(starts)))]

    train_intervals = dataset.intervals[dataset.intervals[:, 1] <= threshold]
    heldout_intervals = dataset.intervals[dataset.intervals[:, 0] >= threshold]
    if len(train_intervals) == 0 or len(heldout_intervals) == 0:
        raise ValueError(
            f"fraction={fraction} leaves {len(train_intervals)} training and "
            f"{len(heldout_intervals)} validation intervals; choose a different value."
        )

    make = lambda iv: NeuronDataSet(  # noqa: E731
        dataset.data, dataset.neurons, iv, dataset.delta_t
    )
    return make(train_intervals), make(heldout_intervals)


def subsample_intervals(intervals, fraction, seed=0):
    """Randomly keep a fraction of the given intervals.

    Used to study how model performance scales with the amount of training
    data. The subset is drawn with a fixed seed for reproducibility and kept
    in chronological order. ``fraction >= 1`` returns the intervals unchanged.
    """
    if fraction >= 1.0:
        return intervals
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must be in range (0, 1].")
    n_total = len(intervals)
    n_keep = max(1, int(round(fraction * n_total)))
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(n_total, size=n_keep, replace=False))
    return intervals[idx]


def extend_intervals_left(intervals, warmup_bins, delta_t, min_time=None):
    """Prepend ``warmup_bins`` bins of real recorded data to each interval.

    Each interval ``[t1, t2]`` becomes ``[t1 - warmup_bins * delta_t, t2]`` so
    that an autoregressive model (and the SMC marginal in PWS) can be primed with
    genuine recorded history before the *scored* window ``[t1, t2]`` begins. This
    is what turns the biased silent-start MI estimate into a warm-up-conditioned
    one: the artificial zero-padded boundary is pushed into the discarded warm-up
    region and has decayed by the time scoring starts.

    Extending by an exact multiple of ``delta_t`` keeps the warm-up length uniform
    (exactly ``warmup_bins`` bins) across all equal-length intervals, so the
    scored region always begins at time-bin index ``warmup_bins`` — a fixed
    boundary the caller can reference when re-basing cumulative quantities.

    Args:
        intervals: (n, 2) array of ``[start, end]`` interval bounds.
        warmup_bins: Number of bins of real history to prepend. ``<= 0`` is a no-op.
        delta_t: Bin width in the same (raw) time units as ``intervals``.
        min_time: If given, raise if any extended start would fall before this
            time (e.g. the recording start), so the warm-up cannot silently run
            off the beginning of the data and break the uniform-length assumption.

    Returns:
        (n, 2) array with the start column shifted left by ``warmup_bins`` bins.
    """
    intervals = np.array(intervals)
    if warmup_bins <= 0:
        return intervals
    extended = intervals.copy()
    extended[:, 0] = intervals[:, 0] - warmup_bins * delta_t
    if min_time is not None and extended[:, 0].min() < min_time:
        raise ValueError(
            f"Warm-up of {warmup_bins} bins pushes an interval start to "
            f"{extended[:, 0].min()} < data start {min_time}; reduce the warm-up."
        )
    return extended


def get_training_intervals(data, interval_length, overlap=0):
    """
    Generate training intervals that avoid the stimulus repetitions since
    those are reserved for validation. Uses overlapping intervals to
    increase the amount of training data.
    """
    # initial partition
    yield partition(
        data["peak_times"][0], data["rep_begin_time"][0], interval_length, overlap
    )

    for x1, x2 in zip(data["rep_end_time"][:-1], data["rep_begin_time"][1:]):
        yield partition(x1, x2, interval_length, overlap)

    # final partition
    yield partition(
        data["rep_end_time"][-1],
        data["peak_times"][-1],
        interval_length,
        overlap,
    )


@overload
def load_train_val_datasets(
    dataset_path,
    neurons,
    interval_length=INTERVAL_LENGTH,
    interval_overlap=INTERVAL_OVERLAP,
    pws_cutoff: None = None,
    train_fraction: float = 1.0,
    train_subsample_seed: int = 0,
) -> tuple[NeuronDataSet, NeuronDataSet]: ...


@overload
def load_train_val_datasets(
    dataset_path,
    neurons,
    interval_length=INTERVAL_LENGTH,
    interval_overlap=INTERVAL_OVERLAP,
    *,
    pws_cutoff: float,
    train_fraction: float = 1.0,
    train_subsample_seed: int = 0,
) -> tuple[NeuronDataSet, NeuronDataSet, NeuronDataSet]: ...


def load_train_val_datasets(
    dataset_path,
    neurons,
    interval_length=INTERVAL_LENGTH,
    interval_overlap=INTERVAL_OVERLAP,
    pws_cutoff=None,
    train_fraction=1.0,
    train_subsample_seed=0,
):
    """
    Load training and validation datasets from a .mat file.

    Args:
        dataset_path: Path to the .mat file
        neurons: List of neuron indices to include
        interval_length: Length of training intervals (in 0.1ms units)
        interval_overlap: Overlap between training intervals (in 0.1ms units)
        pws_cutoff: Time cutoff (in 0.1ms units) for splitting training data.
            If set, training intervals before the cutoff are used for training,
            and intervals after the cutoff are reserved for PWS estimation.
        train_fraction: Fraction of the (post-cutoff) training intervals to keep.
            Used to study how performance scales with the amount of training
            data. Defaults to 1.0 (use everything).
        train_subsample_seed: Seed for the random training-interval subset.

    Returns:
        tuple: (train_dataset, validation_dataset) if pws_cutoff is None,
               (train_dataset, validation_dataset, pws_dataset) if pws_cutoff is set
    """
    data = scipy.io.loadmat(dataset_path, squeeze_me=True, appendmat=False)

    all_training_intervals = np.concatenate(
        list(get_training_intervals(data, interval_length, interval_overlap))
    )
    validation_intervals = np.column_stack(
        (data["rep_begin_time"], data["rep_end_time"])
    )

    if pws_cutoff is not None:
        train_mask = all_training_intervals[:, 1] <= pws_cutoff
        pws_mask = all_training_intervals[:, 0] >= pws_cutoff
        training_intervals = all_training_intervals[train_mask]
        pws_intervals = all_training_intervals[pws_mask]

        training_intervals = subsample_intervals(
            training_intervals, train_fraction, train_subsample_seed
        )

        train_dataset = NeuronDataSet(data, neurons, training_intervals)
        validation_dataset = NeuronDataSet(data, neurons, validation_intervals)
        pws_dataset = NeuronDataSet(data, neurons, pws_intervals)

        return train_dataset, validation_dataset, pws_dataset

    all_training_intervals = subsample_intervals(
        all_training_intervals, train_fraction, train_subsample_seed
    )
    train_dataset = NeuronDataSet(data, neurons, all_training_intervals)
    validation_dataset = NeuronDataSet(data, neurons, validation_intervals)

    return train_dataset, validation_dataset
