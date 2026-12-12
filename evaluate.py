"""evaluate.py - Compute BLEU scores for the image captioning model on the test set.

Usage (run from the project folder, where best_model.pt and model.py are):
    python evaluate.py
"""
import os
import re
from collections import defaultdict

import pandas as pd
import torch
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from PIL import Image
from torchvision import transforms

from beam_search import beam_search_caption
from model import ImageCaptionModel

# ---------------- Settings ----------------
DATASET_DIR = "dataset"
IMAGES_DIR = os.path.join(DATASET_DIR, "Images")
CAPTIONS_FILE = os.path.join(DATASET_DIR, "captions.txt")
TEST_CSV = os.path.join(DATASET_DIR, "splits", "test.csv")
CHECKPOINT = "best_model.pt"  # try "latest_model.pt" to compare
MAX_LENGTH = 49
BEAM_SIZE = 3  # 1 = greedy, 3-5 = beam search
NO_REPEAT_NGRAM = 2 # 0 = off; 2 or 3 blocks repeated phrases
MAX_IMAGES = None  # Use e.g. 50 for a quick check, None for the full test set

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Same preprocessing as app.py
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# ---------------- Model and caption generation (same as app.py) ----------------
def load_model():
    checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=False)

    vocab_stoi = checkpoint["vocab_stoi"]
    vocab_itos = checkpoint["vocab_itos"]
    config = checkpoint["config"]

    model = ImageCaptionModel(
        vocab_size=len(vocab_stoi),
        embed_size=config["embed_size"],
        num_heads=config["num_heads"],
        num_layers=config["num_layers"],
        max_length=config["max_length"],
        freeze_encoder=config["freeze_encoder"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    return model, vocab_stoi, vocab_itos


def to_id_list(output):
    """Turn whatever generate_caption_beam returns into a flat list of token ids."""
    if torch.is_tensor(output):
        output = output.tolist()
    if output and isinstance(output[0], (list, tuple)):
        output = output[0]
    return [int(t) for t in output]


def decode_caption(token_ids, vocab_itos):
    words = []
    for token_id in token_ids:
        token_id = int(token_id)
        if token_id == 2:  # <end>
            break
        if token_id in (0, 1):  # <pad>, <start>
            continue
        words.append(vocab_itos.get(token_id, vocab_itos.get(str(token_id), "<unk>")))
    return " ".join(words)


def generate_caption(model, vocab_stoi, vocab_itos, image_path):
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.inference_mode():
        generated_ids = beam_search_caption(
            model,
            images=image_tensor,
            start_token=vocab_stoi["<start>"],
            end_token=vocab_stoi["<end>"],
            max_length=MAX_LENGTH,
            beam_size=BEAM_SIZE,
            no_repeat_ngram=NO_REPEAT_NGRAM,
        )
    return decode_caption(to_id_list(generated_ids), vocab_itos)


# ---------------- Data loading ----------------
def clean(text):
    """Lowercase, strip punctuation, and return a list of words."""
    text = re.sub(r"[^a-z0-9 ]", " ", text.lower())
    return text.split()


def load_captions(path):
    """Build {image_name: [captions]} from captions.txt."""
    caps = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if "\t" in line:
                img, cap = line.split("\t", 1)
            elif "," in line:
                img, cap = line.split(",", 1)
            else:
                continue
            img = img.split("#")[0].strip()
            if img.lower() in ("image", "image_name", "filename"):
                continue  # skip the header line
            caps[img].append(cap.strip().strip('"'))
    return caps


def load_test_images(path):
    """Read unique image names from test.csv."""
    df = pd.read_csv(path)
    names = ("image", "image_name", "filename", "file", "img")
    col = next((c for c in df.columns if c.lower() in names), df.columns[0])
    return list(dict.fromkeys(df[col].astype(str).str.strip()))


# ---------------- Main ----------------
def main():
    caps = load_captions(CAPTIONS_FILE)
    images = load_test_images(TEST_CSV)
    if MAX_IMAGES:
        images = images[:MAX_IMAGES]

    model, vocab_stoi, vocab_itos = load_model()
    references, hypotheses = [], []
    shown, skipped = 0, 0

    for i, name in enumerate(images, 1):
        real = caps.get(name)
        path = os.path.join(IMAGES_DIR, name)
        if not real or not os.path.exists(path):
            skipped += 1
            continue

        pred = generate_caption(model, vocab_stoi, vocab_itos, path)
        hypotheses.append(clean(pred))
        references.append([clean(c) for c in real])

        if shown < 3:
            print(f"\nImage : {name}\nPred  : {pred}\nReal  : {real[0]}")
            shown += 1
        if i % 100 == 0:
            print(f"{i}/{len(images)} images done")

    print(f"\nEvaluated: {len(hypotheses)} images, skipped: {skipped}")
    if not hypotheses:
        print("No images were evaluated. Check the paths to test.csv, captions.txt and Images.")
        return

    sf = SmoothingFunction().method1
    print("BLEU-1:", round(corpus_bleu(references, hypotheses, weights=(1, 0, 0, 0), smoothing_function=sf), 4))
    print("BLEU-2:", round(corpus_bleu(references, hypotheses, weights=(0.5, 0.5, 0, 0), smoothing_function=sf), 4))
    print("BLEU-3:", round(corpus_bleu(references, hypotheses, weights=(1 / 3, 1 / 3, 1 / 3, 0), smoothing_function=sf), 4))
    print("BLEU-4:", round(corpus_bleu(references, hypotheses, smoothing_function=sf), 4))


if __name__ == "__main__":
    main()