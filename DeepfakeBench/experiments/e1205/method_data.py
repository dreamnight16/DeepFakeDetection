"""Add canonical training paths without changing native augmentation or sampling."""
from dataset.abstract_dataset import DeepfakeAbstractBaseDataset
from e1201_protocol import canonical


class IndexedTrainDataset(DeepfakeAbstractBaseDataset):
    def __getitem__(self, index, no_norm=False):
        item = super().__getitem__(index, no_norm)
        return item, canonical(self.image_list[index])

    @staticmethod
    def collate_fn(batch):
        tensors, paths = zip(*batch)
        data = DeepfakeAbstractBaseDataset.collate_fn(tensors)
        data["name"] = paths
        return data
