"""
Quickstart for the Pro Sound Effects AI/ML sample dataset.

Loads the (gated, free) sample from the Hugging Face Hub, resamples audio on the
fly, builds a PyTorch DataLoader, and prints a short metadata summary so you can
see the structure before wiring it into your own pipeline.

Usage:
    huggingface-cli login            # one-time, gated dataset
    pip install datasets soundfile torch
    python quickstart.py --repo ORG/repo-name

Replace ORG/repo-name with the published dataset id.
"""

import argparse
from collections import Counter

import torch
from torch.utils.data import DataLoader
from datasets import load_dataset, Audio


def build_dataloader(repo: str, split: str = "train",
                     target_sr: int = 16_000, batch_size: int = 8):
    """Load the sample and return (dataset, dataloader)."""
    ds = load_dataset(repo, split=split)

    # Decode + resample audio on access. 16 kHz is a common default for
    # classification / ASR front-ends; change to suit your model.
    if "audio" in ds.column_names:
        ds = ds.cast_column("audio", Audio(sampling_rate=target_sr))

    def collate(batch):
        waveforms = [torch.tensor(x["audio"]["array"], dtype=torch.float32)
                     for x in batch]
        # Pad to the longest clip in the batch.
        lengths = [w.shape[0] for w in waveforms]
        padded = torch.zeros(len(waveforms), max(lengths))
        for i, w in enumerate(waveforms):
            padded[i, : w.shape[0]] = w
        meta = [{k: v for k, v in x.items() if k != "audio"} for x in batch]
        return {"waveforms": padded, "lengths": torch.tensor(lengths), "meta": meta}

    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=collate)
    return ds, loader


def summarize(ds):
    print(f"\nLoaded {len(ds)} clips")
    print("Columns:", ds.column_names)

    # Print a category distribution if a category-like field exists.
    for field in ("category", "subcategory", "CatID", "label"):
        if field in ds.column_names:
            counts = Counter(ds[field])
            print(f"\nTop values for '{field}':")
            for value, n in counts.most_common(10):
                print(f"  {value!s:40s} {n}")
            break

    print("\nExample row (metadata only):")
    row = {k: v for k, v in ds[0].items() if k != "audio"}
    for k, v in row.items():
        print(f"  {k}: {v}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, help="HF dataset id, e.g. ORG/repo-name")
    parser.add_argument("--split", default="train")
    parser.add_argument("--target-sr", type=int, default=16_000)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    ds, loader = build_dataloader(args.repo, args.split, args.target_sr, args.batch_size)
    summarize(ds)

    batch = next(iter(loader))
    print(f"\nOne batch: waveforms {tuple(batch['waveforms'].shape)}, "
          f"{len(batch['meta'])} metadata records")
    print("Ready to train. Swap in your model and go.")


if __name__ == "__main__":
    main()
