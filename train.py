import os
import csv
import random
import torch
import torch.nn as nn

from torch.optim import AdamW
from tqdm import tqdm

from dataset import (
    load_captions,
    build_vocabulary,
    get_loader,
    get_transform
)

from model import ImageCaptionModel


# ---------------- CONFIGURATION ----------------

IMAGE_DIR = "dataset/Images"
CAPTIONS_FILE = "dataset/captions.txt"

BATCH_SIZE = 16
EPOCHS = 20
LEARNING_RATE = 0.0001

EMBED_SIZE = 512
NUM_HEADS = 8
NUM_LAYERS = 3
MAX_LENGTH = 50

FREQ_THRESHOLD = 2
CHECKPOINT_DIR = "checkpoints"
SPLIT_DIR = "dataset/splits"

LATEST_CHECKPOINT = os.path.join(
    CHECKPOINT_DIR, "latest_model.pt"
)

BEST_CHECKPOINT = os.path.join(
    CHECKPOINT_DIR, "best_model.pt"
)

NUM_WORKERS = 0
SEED = 42


# ---------------- DATASET SPLITTING ----------------

def create_splits():

    print("\nCreating dataset splits...")

    random.seed(SEED)

    records = load_captions(CAPTIONS_FILE)

    image_names = sorted(set(row[0] for row in records))
    random.shuffle(image_names)

    total_images = len(image_names)

    train_end = int(total_images * 0.80)
    val_end = int(total_images * 0.90)

    train_images = set(image_names[:train_end])
    val_images = set(image_names[train_end:val_end])
    test_images = set(image_names[val_end:])

    os.makedirs(SPLIT_DIR, exist_ok=True)

    splits = {
        "train": train_images,
        "val": val_images,
        "test": test_images
    }

    paths = {}

    for split_name, image_set in splits.items():

        split_records = [
            row for row in records
            if row[0] in image_set
        ]

        split_path = os.path.join(
            SPLIT_DIR,
            f"{split_name}.csv"
        )

        with open(
            split_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)
            writer.writerow(["image", "caption"])
            writer.writerows(split_records)

        paths[split_name] = split_path

        print(
            f"{split_name}: "
            f"{len(image_set)} images, "
            f"{len(split_records)} captions"
        )

    assert train_images.isdisjoint(val_images)
    assert train_images.isdisjoint(test_images)
    assert val_images.isdisjoint(test_images)

    print("Dataset splitting completed successfully.")

    return paths


# ---------------- VALIDATION ----------------

def validate(model, loader, criterion, device):

    model.eval()

    total_loss = 0
    total_batches = 0

    with torch.no_grad():

        for images, captions in tqdm(
            loader,
            desc="Validation"
        ):

            images = images.to(device)
            captions = captions.to(device)

            outputs = model(images, captions)

            targets = captions[:, 1:]

            loss = criterion(
                outputs.reshape(-1, outputs.size(-1)),
                targets.reshape(-1)
            )

            total_loss += loss.item()
            total_batches += 1

    return total_loss / max(total_batches, 1)


# ---------------- SAVE CHECKPOINT ----------------

def save_checkpoint(
    path,
    epoch,
    model,
    optimizer,
    vocab,
    best_val_loss
):

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "vocab_stoi": vocab.stoi,
        "vocab_itos": vocab.itos,
        "best_val_loss": best_val_loss,

        "config": {
            "embed_size": EMBED_SIZE,
            "num_heads": NUM_HEADS,
            "num_layers": NUM_LAYERS,
            "max_length": MAX_LENGTH,
            "freeze_encoder": True
        }
    }

    torch.save(checkpoint, path)


# ---------------- TRAINING ----------------

def train():

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    split_paths = create_splits()

    vocab = build_vocabulary(
        split_paths["train"],
        freq_threshold=FREQ_THRESHOLD
    )

    print("Vocabulary size:", len(vocab))

    transform = get_transform()

    train_loader = get_loader(
        root_dir=IMAGE_DIR,
        captions_file=split_paths["train"],
        vocab=vocab,
        batch_size=BATCH_SIZE,
        transform=transform,
        shuffle=True,
        num_workers=NUM_WORKERS,
        max_length=MAX_LENGTH
    )

    val_loader = get_loader(
        root_dir=IMAGE_DIR,
        captions_file=split_paths["val"],
        vocab=vocab,
        batch_size=BATCH_SIZE,
        transform=transform,
        shuffle=False,
        num_workers=NUM_WORKERS,
        max_length=MAX_LENGTH
    )

    model = ImageCaptionModel(
        vocab_size=len(vocab),
        embed_size=EMBED_SIZE,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        max_length=MAX_LENGTH,
        freeze_encoder=True
    ).to(device)

    model.vit.eval()

    criterion = nn.CrossEntropyLoss(
        ignore_index=vocab.stoi["<pad>"]
    )

    optimizer = AdamW(
        filter(
            lambda p: p.requires_grad,
            model.parameters()
        ),
        lr=LEARNING_RATE
    )

    start_epoch = 0
    best_val_loss = float("inf")

    # -------- RESUME TRAINING --------

    if os.path.exists(LATEST_CHECKPOINT):

        print("\nLatest checkpoint found!")

        checkpoint = torch.load(
            LATEST_CHECKPOINT,
            map_location=device,
            weights_only=False
        )

        if checkpoint["vocab_stoi"] != vocab.stoi:
            raise ValueError(
                "Vocabulary mismatch! Cannot safely resume."
            )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        start_epoch = checkpoint["epoch"]

        best_val_loss = checkpoint.get(
            "best_val_loss",
            float("inf")
        )

        print("Resuming after epoch:", start_epoch)

    else:

        print("\nNo checkpoint found.")
        print("Starting from Epoch 1.")

    # -------- TRAINING EPOCHS --------

    for epoch in range(start_epoch, EPOCHS):

        model.train()
        model.vit.eval()

        total_train_loss = 0

        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{EPOCHS}"
        )

        for images, captions in progress:

            images = images.to(device)
            captions = captions.to(device)

            optimizer.zero_grad()

            outputs = model(images, captions)

            targets = captions[:, 1:]

            loss = criterion(
                outputs.reshape(-1, outputs.size(-1)),
                targets.reshape(-1)
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            total_train_loss += loss.item()

            progress.set_postfix(
                loss=f"{loss.item():.4f}"
            )

        avg_train_loss = (
            total_train_loss / max(len(train_loader), 1)
        )

        avg_val_loss = validate(
            model,
            val_loader,
            criterion,
            device
        )

        print(f"\nEpoch: {epoch + 1}")
        print(f"Training Loss: {avg_train_loss:.4f}")
        print(f"Validation Loss: {avg_val_loss:.4f}")

        # -------- SAVE BEST MODEL --------

        if avg_val_loss < best_val_loss:

            best_val_loss = avg_val_loss

            save_checkpoint(
                BEST_CHECKPOINT,
                epoch + 1,
                model,
                optimizer,
                vocab,
                best_val_loss
            )

            print("Best model checkpoint saved!")

        # -------- SAVE LATEST MODEL --------

        save_checkpoint(
            LATEST_CHECKPOINT,
            epoch + 1,
            model,
            optimizer,
            vocab,
            best_val_loss
        )

        print("Latest checkpoint saved!")

    print("\nTraining completed.")
    print("Best validation loss:", best_val_loss)


if __name__ == "__main__":
    train()
