import re

import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

from beam_search import beam_search_caption
from model import ImageCaptionModel


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Image Caption Generator",
    page_icon="🖼️",
    layout="centered"
)

st.title("🖼️ Image Caption Generator")

st.write(
    "Upload an image and generate its caption "
    "using ViT + Transformer."
)

# Beam size control: 1 = greedy, 3-5 usually gives the best captions
beam_size = st.sidebar.slider("Beam size", min_value=1, max_value=5, value=3)

# Blocks repeated phrases such as "a red shirt and a red shirt" (0 = off)
no_repeat = st.sidebar.selectbox("Block repeated phrases (n-gram size)", [0, 2, 3, 4], index=1)


# ---------------- DEVICE ----------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ---------------- IMAGE TRANSFORM ----------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():

    checkpoint = torch.load(
        "best_model.pt",
        map_location=device,
        weights_only=False
    )

    vocab_stoi = checkpoint["vocab_stoi"]
    vocab_itos = checkpoint["vocab_itos"]

    config = checkpoint["config"]

    model = ImageCaptionModel(
        vocab_size=len(vocab_stoi),
        embed_size=config["embed_size"],
        num_heads=config["num_heads"],
        num_layers=config["num_layers"],
        max_length=config["max_length"],
        freeze_encoder=config["freeze_encoder"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)
    model.eval()

    return model, vocab_stoi, vocab_itos


# ---------------- DECODE CAPTION ----------------

def decode_caption(token_ids, vocab_itos):

    words = []

    for token_id in token_ids:

        token_id = int(token_id)

        if token_id == 2:
            break

        if token_id == 1 or token_id == 0:
            continue

        word = vocab_itos.get(
            token_id,
            vocab_itos.get(str(token_id), "<unk>")
        )

        words.append(word)

    return " ".join(words)


def clean_caption(text):
    """Tidy the caption: fix spaces before punctuation, drop repeated
    words, and capitalise the first letter."""

    text = re.sub(r"\s+([.,!?])", r"\1", text).strip()
    text = re.sub(r"\b(\w+)(\s+\1\b)+", r"\1", text)

    return text[:1].upper() + text[1:] if text else text


def to_id_list(output):
    """Turn whatever generate_caption_beam returns into a flat list of token ids."""
    if torch.is_tensor(output):
        output = output.tolist()
    if output and isinstance(output[0], (list, tuple)):
        output = output[0]
    return [int(t) for t in output]


# ---------------- IMAGE UPLOAD ----------------

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(
        uploaded_file
    ).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    if st.button("Generate Caption"):

        try:

            with st.spinner("Generating caption..."):

                model, vocab_stoi, vocab_itos = load_model()

                image_tensor = transform(image)

                image_tensor = image_tensor.unsqueeze(0)

                image_tensor = image_tensor.to(device)

                with torch.inference_mode():

                    generated_ids = beam_search_caption(
                        model,
                        images=image_tensor,
                        start_token=vocab_stoi["<start>"],
                        end_token=vocab_stoi["<end>"],
                        max_length=49,
                        beam_size=beam_size,
                        no_repeat_ngram=no_repeat
                    )

                caption = clean_caption(
                    decode_caption(
                        to_id_list(generated_ids),
                        vocab_itos
                    )
                )

            st.subheader("Generated Caption")

            st.success(caption if caption else "No caption generated.")

        except Exception as e:

            st.error(f"Prediction Error: {e}")


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    f"Model: ViT + Transformer | Device: {device}"
)