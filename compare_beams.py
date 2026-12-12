"""compare_beams.py - Compare BLEU scores for different decoding settings.

Needs the new evaluate.py and beam_search.py in the same folder.
Usage:
    python compare_beams.py
"""
import os

from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu

import evaluate as ev

BEAM_SIZES = [3]  # 1 = greedy decoding; try [1, 3, 5] to compare beam sizes
NO_REPEAT_OPTIONS = [0, 2, 3]  # 0 = off; 2 or 3 blocks repeated phrases
NUM_IMAGES = 200  # Use None for the full test set (slower)


def main():
    caps = ev.load_captions(ev.CAPTIONS_FILE)
    images = ev.load_test_images(ev.TEST_CSV)
    images = [
        n for n in images
        if caps.get(n) and os.path.exists(os.path.join(ev.IMAGES_DIR, n))
    ]
    if NUM_IMAGES:
        images = images[:NUM_IMAGES]
    print(f"Comparing settings on {len(images)} test images\n")

    model, vocab_stoi, vocab_itos = ev.load_model()
    sf = SmoothingFunction().method1
    results = []

    for beam in BEAM_SIZES:
        for nr in NO_REPEAT_OPTIONS:
            ev.BEAM_SIZE = beam  # evaluate.generate_caption reads these values
            ev.NO_REPEAT_NGRAM = nr
            references, hypotheses = [], []

            for name in images:
                path = os.path.join(ev.IMAGES_DIR, name)
                pred = ev.generate_caption(model, vocab_stoi, vocab_itos, path)
                hypotheses.append(ev.clean(pred))
                references.append([ev.clean(c) for c in caps[name]])

            b1 = corpus_bleu(references, hypotheses, weights=(1, 0, 0, 0), smoothing_function=sf)
            b4 = corpus_bleu(references, hypotheses, smoothing_function=sf)
            results.append((beam, nr, b1, b4))
            print(f"beam={beam} no_repeat={nr}:  BLEU-1={b1:.4f}  BLEU-4={b4:.4f}")

    best = max(results, key=lambda r: r[3])
    print("\n--- Summary ---")
    print("beam  no_repeat  BLEU-1   BLEU-4")
    for beam, nr, b1, b4 in results:
        print(f"{beam:<5} {nr:<10} {b1:.4f}   {b4:.4f}")
    print(f"\nBest by BLEU-4: beam={best[0]}, no_repeat={best[1]}")


if __name__ == "__main__":
    main()