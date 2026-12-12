import os
import csv
import re
from collections import Counter

import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

from PIL import Image
from torchvision import transforms


# --------------------------------
# 1. Load Captions
# --------------------------------

def load_captions(captions_file):

    captions = []

    with open(captions_file, "r", encoding="utf-8") as file:

        first_line = file.readline()
        file.seek(0)

        if "," in first_line and "image" in first_line.lower() and "caption" in first_line.lower():

            reader = csv.DictReader(file)

            for row in reader:

                image_name = row.get("image", "").strip()
                caption = row.get("caption", "").strip()

                if image_name and caption:
                    captions.append((image_name, caption))

        else:

            for line in file:

                line = line.strip()

                if not line:
                    continue

                if "\t" in line:
                    image_name, caption = line.split("\t", 1)

                elif "," in line:
                    image_name, caption = line.split(",", 1)

                else:
                    continue

                image_name = image_name.split("#")[0].strip()
                caption = caption.strip()

                if image_name and caption:
                    captions.append((image_name, caption))

    if not captions:
        raise ValueError("No captions found. Check captions.txt format.")

    return captions


# --------------------------------
# 2. Tokenization
# --------------------------------

def tokenize_caption(caption):

    caption = caption.lower()

    tokens = re.findall(r"[a-z0-9]+|[^\w\s]", caption)

    return tokens


# --------------------------------
# 3. Vocabulary
# --------------------------------

class Vocabulary:

    def __init__(self, freq_threshold=2):

        self.freq_threshold = freq_threshold

        self.itos = {
            0: "<pad>",
            1: "<start>",
            2: "<end>",
            3: "<unk>"
        }

        self.stoi = {
            word: index for index, word in self.itos.items()
        }

    def __len__(self):
        return len(self.itos)

    def build_vocabulary(self, captions):

        frequencies = Counter()

        for caption in captions:

            tokens = tokenize_caption(caption)
            frequencies.update(tokens)

        for word, count in frequencies.items():

            if count >= self.freq_threshold:

                index = len(self.itos)

                self.stoi[word] = index
                self.itos[index] = word

    def numericalize(self, caption):

        tokens = tokenize_caption(caption)

        return [
            self.stoi.get(word, self.stoi["<unk>"])
            for word in tokens
        ]


# --------------------------------
# 4. Flickr Dataset
# --------------------------------

class FlickrDataset(Dataset):

    def __init__(
        self,
        root_dir,
        captions_file,
        vocab,
        transform=None,
        max_length=50
    ):

        self.root_dir = root_dir
        self.transform = transform
        self.vocab = vocab
        self.max_length = max_length

        self.data = load_captions(captions_file)

    def __len__(self):

        return len(self.data)

    def __getitem__(self, index):

        image_name, caption = self.data[index]

        image_path = os.path.join(
            self.root_dir,
            image_name
        )

        image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        # Convert caption into token IDs

        numericalized_caption = [
            self.vocab.stoi["<start>"]
        ]

        numericalized_caption += self.vocab.numericalize(caption)

        # Keep total length within max_length

        numericalized_caption = numericalized_caption[
            :self.max_length - 1
        ]

        numericalized_caption.append(
            self.vocab.stoi["<end>"]
        )

        return (
            image,
            torch.tensor(
                numericalized_caption,
                dtype=torch.long
            )
        )


# --------------------------------
# 5. Image Transformation
# --------------------------------

def get_transform():

    return transforms.Compose([

        transforms.Resize((224, 224)),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    ])


# --------------------------------
# 6. Collate Function
# --------------------------------

def collate_fn(batch):

    images = []
    captions = []

    for image, caption in batch:

        images.append(image)
        captions.append(caption)

    images = torch.stack(images)

    captions = pad_sequence(
        captions,
        batch_first=True,
        padding_value=0
    )

    return images, captions


# --------------------------------
# 7. DataLoader
# --------------------------------

def get_loader(
    root_dir,
    captions_file,
    vocab,
    batch_size=16,
    transform=None,
    shuffle=True,
    num_workers=0,
    max_length=50
):

    dataset = FlickrDataset(
        root_dir=root_dir,
        captions_file=captions_file,
        vocab=vocab,
        transform=transform,
        max_length=max_length
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn
    )

    return loader


# --------------------------------
# 8. Build Vocabulary
# --------------------------------

def build_vocabulary(
    captions_file,
    freq_threshold=2
):

    data = load_captions(captions_file)

    captions = [
        caption for _, caption in data
    ]

    vocab = Vocabulary(
        freq_threshold=freq_threshold
    )

    vocab.build_vocabulary(captions)

    return vocab