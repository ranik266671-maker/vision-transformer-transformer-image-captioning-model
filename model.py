import torch
import torch.nn as nn

from transformers import ViTModel


class ImageCaptionModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        embed_size=512,
        num_heads=8,
        num_layers=3,
        dropout=0.1,
        max_length=50,
        freeze_encoder=True
    ):
        super().__init__()

        # 1. Pretrained Vision Transformer Encoder
        self.vit = ViTModel.from_pretrained(
            "google/vit-base-patch16-224-in21k"
        )

        # ViT output dimension = 768
        self.feature_projection = nn.Linear(
            768, embed_size
        )

        # Freeze pretrained ViT initially
        if freeze_encoder:
            for param in self.vit.parameters():
                param.requires_grad = False

        # 2. Word Embedding
        self.embedding = nn.Embedding(
            vocab_size,
            embed_size,
            padding_idx=0
        )

        # 3. Positional Embedding
        self.position_embedding = nn.Embedding(
            max_length,
            embed_size
        )

        # 4. Transformer Decoder Layer
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_size,
            nhead=num_heads,
            dim_feedforward=2048,
            dropout=dropout,
            batch_first=True
        )

        # 5. Transformer Decoder
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_layers
        )

        # 6. Final Output Layer
        self.output_layer = nn.Linear(
            embed_size,
            vocab_size
        )

        self.embed_size = embed_size
        self.max_length = max_length

    # --------------------------------
    # Extract Image Features
    # --------------------------------

    def encode_image(self, images):

        if not any(p.requires_grad for p in self.vit.parameters()):
            with torch.no_grad():
                features = self.vit(
                    pixel_values=images
                ).last_hidden_state
        else:
            features = self.vit(
                pixel_values=images
            ).last_hidden_state

        features = self.feature_projection(features)

        return features

    # --------------------------------
    # Create Causal Attention Mask
    # --------------------------------

    def create_causal_mask(self, length, device):

        return torch.triu(
            torch.ones(
                length,
                length,
                dtype=torch.bool,
                device=device
            ),
            diagonal=1
        )

    # --------------------------------
    # Forward Pass
    # --------------------------------

    def forward(self, images, captions):

        # Extract image features
        image_features = self.encode_image(images)

        # Input captions exclude the last token
        captions = captions[:, :-1]

        batch_size, seq_length = captions.shape

        # Word positions
        positions = torch.arange(
            seq_length,
            device=captions.device
        ).unsqueeze(0).expand(batch_size, -1)

        # Word embeddings
        word_embeddings = self.embedding(captions)

        # Add positional embeddings
        position_embeddings = self.position_embedding(
            positions
        )

        decoder_input = (
            word_embeddings + position_embeddings
        )

        # Causal mask
        causal_mask = self.create_causal_mask(
            seq_length,
            captions.device
        )

        # Padding mask
        padding_mask = captions.eq(0)

        # Transformer Decoder
        decoder_output = self.transformer_decoder(
            tgt=decoder_input,
            memory=image_features,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=padding_mask
        )

        # Predict vocabulary logits
        outputs = self.output_layer(decoder_output)

        return outputs

    # --------------------------------
    # Generate Caption
    # --------------------------------

    @torch.no_grad()
    def generate_caption_beam(
        self,
        images,
        start_token,
        end_token,
        max_length=30,
        beam_size=3
    ):

        self.eval()

        image_features = self.encode_image(images)

        batch_size = images.size(0)

        captions = torch.full(
            (batch_size, 1),
            start_token,
            dtype=torch.long,
            device=images.device
        )

        for _ in range(max_length):

            seq_length = captions.size(1)

            positions = torch.arange(
                seq_length,
                device=images.device
            ).unsqueeze(0).expand(batch_size, -1)

            word_embeddings = self.embedding(captions)

            position_embeddings = self.position_embedding(
                positions
            )

            decoder_input = (
                word_embeddings + position_embeddings
            )

            causal_mask = self.create_causal_mask(
                seq_length,
                images.device
            )

            decoder_output = self.transformer_decoder(
                tgt=decoder_input,
                memory=image_features,
                tgt_mask=causal_mask
            )

            logits = self.output_layer(
                decoder_output[:, -1, :]
            )

            logits[:, 0] = float('-inf')
            logits[:, start_token] = float("-inf")

            next_word = logits.argmax(dim=-1)

            captions = torch.cat(
                [captions, next_word.unsqueeze(1)],
                dim=1
            )

            if (next_word == end_token).all():
                break

        return captions