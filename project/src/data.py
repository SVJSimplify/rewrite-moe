from __future__ import annotations
import random
from dataclasses import dataclass
from typing import List, Tuple
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


@dataclass
class TaskData:
    train: Dataset
    test: Dataset
    classes: Tuple[int, ...]


class RemappedSubset(Dataset):
    """Subset that retains original 0..9 labels (class-incremental protocol)."""
    def __init__(self, dataset: Dataset, indices: List[int]):
        self.dataset = dataset
        self.indices = indices
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, idx):
        return self.dataset[self.indices[idx]]


def build_split_mnist(root: str, seed: int = 17, download: bool = True):
    """Five sequential tasks, two classes per task; labels remain global 0..9."""
    tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    train_ds = datasets.MNIST(root=root, train=True, download=download, transform=tfm)
    test_ds = datasets.MNIST(root=root, train=False, download=download, transform=tfm)
    order = list(range(10))
    random.Random(seed).shuffle(order)
    tasks = []
    train_targets = torch.as_tensor(train_ds.targets)
    test_targets = torch.as_tensor(test_ds.targets)
    for i in range(5):
        classes = tuple(order[2*i:2*i+2])
        tr_idx = torch.where(torch.isin(train_targets, torch.tensor(classes)))[0].tolist()
        te_idx = torch.where(torch.isin(test_targets, torch.tensor(classes)))[0].tolist()
        tasks.append(TaskData(RemappedSubset(train_ds, tr_idx), RemappedSubset(test_ds, te_idx), classes))
    return tasks, test_ds


def make_loader(dataset, batch_size: int, shuffle: bool, seed: int, workers: int = 2):
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), generator=gen, persistent_workers=workers > 0)


def build_synthetic_split_mnist(seed: int = 17, train_per_class: int = 120, test_per_class: int = 40):
    """Offline smoke-test stream with class-specific 28x28 patterns; not a scientific benchmark."""
    import torch
    from torch.utils.data import TensorDataset
    g = torch.Generator().manual_seed(seed)
    prototypes = torch.randn(10, 1, 28, 28, generator=g)
    # Add simple class-specific geometric signal on top of random prototypes.
    for c in range(10):
        prototypes[c, 0, c*2:(c*2)+2, :] += 2.0
        prototypes[c, 0, :, c*2:(c*2)+2] += 1.0
    def make(n):
        xs=[]; ys=[]
        for c in range(10):
            xs.append(prototypes[c].unsqueeze(0) + 0.35*torch.randn(n,1,28,28,generator=g))
            ys.append(torch.full((n,),c,dtype=torch.long))
        x=torch.cat(xs); y=torch.cat(ys)
        perm=torch.randperm(len(y),generator=g)
        return TensorDataset(x[perm],y[perm])
    train_ds, test_ds = make(train_per_class), make(test_per_class)
    train_targets, test_targets = train_ds.tensors[1], test_ds.tensors[1]
    order=list(range(10)); random.Random(seed).shuffle(order)
    tasks=[]
    for i in range(5):
        classes=tuple(order[2*i:2*i+2])
        tr=torch.where(torch.isin(train_targets,torch.tensor(classes)))[0].tolist()
        te=torch.where(torch.isin(test_targets,torch.tensor(classes)))[0].tolist()
        tasks.append(TaskData(RemappedSubset(train_ds,tr),RemappedSubset(test_ds,te),classes))
    return tasks, test_ds


class PermutedDataset(Dataset):
    def __init__(self, base, permutation):
        self.base = base
        self.permutation = permutation
    def __len__(self): return len(self.base)
    def __getitem__(self, index):
        x, y = self.base[index]
        return x.flatten()[self.permutation].reshape(1, 28, 28), y


def build_split_fashion_mnist(root: str, seed: int = 17, download: bool = True):
    """Five class-incremental tasks from Fashion-MNIST, global labels 0..9."""
    tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
    train_ds = datasets.FashionMNIST(root=root, train=True, download=download, transform=tfm)
    test_ds = datasets.FashionMNIST(root=root, train=False, download=download, transform=tfm)
    order = list(range(10)); random.Random(seed).shuffle(order)
    train_targets, test_targets = torch.as_tensor(train_ds.targets), torch.as_tensor(test_ds.targets)
    tasks = []
    for i in range(5):
        classes = tuple(order[2*i:2*i+2])
        tr = torch.where(torch.isin(train_targets, torch.tensor(classes)))[0].tolist()
        te = torch.where(torch.isin(test_targets, torch.tensor(classes)))[0].tolist()
        tasks.append(TaskData(RemappedSubset(train_ds, tr), RemappedSubset(test_ds, te), classes))
    return tasks, test_ds


def build_permuted_mnist(root: str, seed: int = 17, num_tasks: int = 5, download: bool = True):
    """Domain-incremental benchmark: all classes recur under task-specific pixel permutations."""
    tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    train_base = datasets.MNIST(root=root, train=True, download=download, transform=tfm)
    test_base = datasets.MNIST(root=root, train=False, download=download, transform=tfm)
    g = torch.Generator().manual_seed(seed)
    tasks = []
    for task_id in range(num_tasks):
        perm = torch.randperm(28 * 28, generator=g)
        tasks.append(TaskData(PermutedDataset(train_base, perm), PermutedDataset(test_base, perm), tuple(range(10))))
    return tasks, test_base


def build_split_cifar100(root: str, seed: int = 17, download: bool = True):
    """Ten class-incremental tasks from CIFAR-100, ten classes per task."""
    train_tfm = transforms.Compose([
        transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    ])
    test_tfm = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    ])
    train_ds = datasets.CIFAR100(root=root, train=True, download=download, transform=train_tfm)
    test_ds = datasets.CIFAR100(root=root, train=False, download=download, transform=test_tfm)
    order = list(range(100)); random.Random(seed).shuffle(order)
    train_targets, test_targets = torch.as_tensor(train_ds.targets), torch.as_tensor(test_ds.targets)
    tasks = []
    for i in range(10):
        classes = tuple(order[10*i:10*i+10])
        tr = torch.where(torch.isin(train_targets, torch.tensor(classes)))[0].tolist()
        te = torch.where(torch.isin(test_targets, torch.tensor(classes)))[0].tolist()
        tasks.append(TaskData(RemappedSubset(train_ds, tr), RemappedSubset(test_ds, te), classes))
    return tasks, test_ds
