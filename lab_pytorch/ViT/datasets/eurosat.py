import os
import torch
import torchvision.datasets as datasets
import re
from torchvision.datasets import EuroSAT as TorchvisionEuroSAT
from sklearn.model_selection import train_test_split
from PIL import Image
from tqdm import tqdm
import shutil

def download_and_prepare_eurosat(location='~/data'):
    location = os.path.expanduser(location)
    split_root = os.path.join(location, "EuroSAT_splits")
    
    if os.path.exists(split_root):
        return
    
    raw_dataset = TorchvisionEuroSAT(
        root=location,
        download=True
    )

    targets = raw_dataset.targets
    indices = list(range(len(targets)))

    train_idx, valtest_idx = train_test_split(
        indices, test_size=0.2, stratify=targets, random_state=42
    )
    val_idx, test_idx = train_test_split(
        valtest_idx, test_size=0.5, stratify=[targets[i] for i in valtest_idx], random_state=42
    )

    split_dict = {
        'train': train_idx,
        'val': val_idx,
        'test': test_idx,
    }

    for split, split_indices in split_dict.items():
        for idx in tqdm(split_indices, desc=f"Saving {split}"):
            img: Image.Image = raw_dataset[idx][0]
            label = raw_dataset.classes[targets[idx]]
            class_dir = os.path.join(split_root, split, label)
            os.makedirs(class_dir, exist_ok=True)
            img_path = os.path.join(class_dir, f"{idx}.jpg")
            img.save(img_path)
    
def pretify_classname(classname):
    l = re.findall(r'[A-Z](?:[a-z]+|[A-Z]*(?=[A-Z]|$))', classname)
    l = [i.lower() for i in l]
    out = ' '.join(l)
    if out.endswith('al'):
        return out + ' area'
    return out

class EuroSATBase:
    def __init__(self,
                 preprocess,
                 test_split,
                 location='~/data',
                 batch_size=32,
                 num_workers=16):
        
        download_and_prepare_eurosat(location)

        # Data loading code
        traindir = os.path.join(location, 'EuroSAT_splits', 'train')
        testdir = os.path.join(location, 'EuroSAT_splits', test_split)

        self.train_dataset = datasets.ImageFolder(traindir, transform=preprocess)
        self.train_loader = torch.utils.data.DataLoader(
            self.train_dataset,
            shuffle=True,
            batch_size=batch_size,
            num_workers=num_workers,
        )

        self.test_dataset = datasets.ImageFolder(testdir, transform=preprocess)
        self.test_loader = torch.utils.data.DataLoader(
            self.test_dataset,
            batch_size=batch_size,
            num_workers=num_workers
        )
        idx_to_class = dict((v, k)
                            for k, v in self.train_dataset.class_to_idx.items())
        self.classnames = [idx_to_class[i].replace('_', ' ') for i in range(len(idx_to_class))]
        self.classnames = [pretify_classname(c) for c in self.classnames]
        ours_to_open_ai = {
            'annual crop': 'annual crop land',
            'forest': 'forest',
            'herbaceous vegetation': 'brushland or shrubland',
            'highway': 'highway or road',
            'industrial area': 'industrial buildings or commercial buildings',
            'pasture': 'pasture land',
            'permanent crop': 'permanent crop land',
            'residential area': 'residential buildings or homes or apartments',
            'river': 'river',
            'sea lake': 'lake or sea',
        }
        for i in range(len(self.classnames)):
            self.classnames[i] = ours_to_open_ai[self.classnames[i]]


class EuroSAT(EuroSATBase):
    def __init__(self,
                 preprocess,
                 location='~/data',
                 batch_size=32,
                 num_workers=16):
        super().__init__(preprocess, 'test', location, batch_size, num_workers)


class EuroSATVal(EuroSATBase):
    def __init__(self,
                 preprocess,
                 location='~/data',
                 batch_size=32,
                 num_workers=16):
        super().__init__(preprocess, 'val', location, batch_size, num_workers)
