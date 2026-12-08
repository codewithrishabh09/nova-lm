from torch.utils.data import DataLoader

from nova.data.language_dataset import LanguageModelDataset


def create_dataloader(
    token_ids: list[int],
    block_size: int,
    batch_size: int,
    shuffle: bool = True,
) -> DataLoader:
    dataset = LanguageModelDataset(
        token_ids=token_ids,
        block_size=block_size,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
    )