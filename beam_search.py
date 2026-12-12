"""beam_search.py - Real beam search for ImageCaptionModel (model.py stays unchanged).

It reuses the model's own layers (encode_image, embedding, position_embedding,
create_causal_mask, transformer_decoder, output_layer) and keeps the same rules
as generate_caption_beam: <pad> and <start> can never be generated.

Note: generate_caption_beam in model.py ignores beam_size (it always picks the
single best word, i.e. greedy decoding). This function is the real beam search.
"""
import torch
import torch.nn.functional as F


def _banned_next_tokens(tokens, n):
    """Tokens that would repeat an n-gram already present in `tokens`."""
    if n < 2 or len(tokens) < n:
        return set()
    prefix = tuple(tokens[-(n - 1):])
    banned = set()
    for i in range(len(tokens) - n + 1):
        if tuple(tokens[i:i + n - 1]) == prefix:
            banned.add(tokens[i + n - 1])
    return banned


@torch.no_grad()
def beam_search_caption(model, images, start_token, end_token,
                        max_length=49, beam_size=3, length_penalty=0.7,
                        no_repeat_ngram=0):
    """Return token ids of shape (1, L) for ONE image, like generate_caption_beam().

    images         : preprocessed image tensor, shape (1, 3, 224, 224)
    beam_size      : 1 = greedy; 3-5 keeps several candidate captions per step
    length_penalty : higher values favour longer captions (0 = no normalisation)
    no_repeat_ngram: 0 = off; 2 or 3 blocks repeated phrases such as
                     "a red shirt and a red shirt"
    """
    model.eval()
    device = images.device

    image_features = model.encode_image(images)  # (1, num_patches, embed)

    beams = [([start_token], 0.0)]  # (token ids, sum of log-probabilities)
    finished = []

    for _ in range(max_length):
        n = len(beams)
        captions = torch.tensor([tokens for tokens, _ in beams],
                                dtype=torch.long, device=device)  # (n, T)
        seq_length = captions.size(1)

        positions = torch.arange(seq_length, device=device).unsqueeze(0).expand(n, -1)
        decoder_input = model.embedding(captions) + model.position_embedding(positions)
        causal_mask = model.create_causal_mask(seq_length, device)

        decoder_output = model.transformer_decoder(
            tgt=decoder_input,
            memory=image_features.expand(n, -1, -1),
            tgt_mask=causal_mask,
        )

        logits = model.output_layer(decoder_output[:, -1, :])
        logits[:, 0] = float("-inf")           # never generate <pad>
        logits[:, start_token] = float("-inf")  # never generate <start>
        log_probs = F.log_softmax(logits, dim=-1)

        if no_repeat_ngram >= 2:
            for i, (tokens, _) in enumerate(beams):
                banned = _banned_next_tokens(tokens, no_repeat_ngram)
                if banned:
                    log_probs[i, list(banned)] = float("-inf")

        candidates = []
        for i, (tokens, score) in enumerate(beams):
            top_lp, top_ids = log_probs[i].topk(beam_size)
            for lp, tid in zip(top_lp.tolist(), top_ids.tolist()):
                candidates.append((tokens + [tid], score + lp))

        candidates.sort(key=lambda c: c[1], reverse=True)

        beams = []
        for tokens, score in candidates:
            if tokens[-1] == end_token:
                finished.append((tokens, score))
            else:
                beams.append((tokens, score))
            if len(beams) == beam_size:
                break

        if not beams or len(finished) >= beam_size:
            break

    if not finished:
        finished = beams

    # Length-normalised score so short captions are not unfairly favoured
    best_tokens, _ = max(finished, key=lambda c: c[1] / (len(c[0]) ** length_penalty))
    return torch.tensor([best_tokens], dtype=torch.long, device=device)