# Pro Sound Effects — AI/ML Audio Sample

**The Most Comprehensive Audio Dataset for AI & Machine Learning.**

Loaders, tutorials, and a quickstart for the free Pro Sound Effects (PSE)
evaluation sample — professionally recorded, 100% human-annotated,
UCS-organized sound effects with clean, fully-owned commercial rights.

The audio itself is hosted (gated, free) on the Hugging Face Hub. This repo is
the integration layer: get from "interested" to "running it in my pipeline" in a
couple of minutes.

- 🎧 **Dataset (gated, free):** https://huggingface.co/datasets/ProSoundEffects/pse-audio-sfx-dataset
- 🌐 **About the data:** https://prosoundeffects.com/machine-learning-ai
- 📩 **Larger subsets / licensing:** data@prosoundeffects.com

---

## Why this sample

If you're prototyping with crowdsourced or scraped public audio, you've likely
hit one of these: noisy auto-generated labels, inconsistent recording quality,
or licensing you can't actually clear for a commercial product. This sample is a
clean point of comparison:

- **Uniform, human-written metadata** — UCS category IDs, descriptions, and
  consistent fields across every clip (not best-effort crowd labels).
- **Consistent, professional recordings** — captured and edited by professional
  sound artists.
- **Unambiguous rights** — PSE owns the full library; nothing here carries
  uncertain provenance into your model.
- **Publish your results** — the Research License permits publication with
  citation.

It's deliberately small: enough to benchmark quality and fit, not a production
corpus. When it earns its place in your pipeline, see [Going further](#going-further).

---

## Quickstart

```bash
pip install datasets soundfile torch
huggingface-cli login        # one-time; needed for the gated dataset
```

```python
from datasets import load_dataset

ds = load_dataset("ProSoundEffects/pse-audio-sfx-dataset", split="train")
print(ds)
print(ds[0])
```

Then run the included example for a ready-to-train PyTorch pipeline:

```bash
python quickstart.py --repo "ProSoundEffects/pse-audio-sfx-dataset"
```

See [`quickstart.py`](./quickstart.py) for a `DataLoader`, on-the-fly resampling,
and a metadata summary.

---

## What's in the sample

| | |
|---|---|
| Clips | 102 |
| Duration | ~18 minutes |
| Categories | 28 (Swooshes, Fight, Animals, Destruction, Electricity, Glass, Ambience, Explosions, …) |
| Format | WAV · 48 / 96 / 192 kHz · 16- & 24-bit · mono, stereo & multichannel |
| Metadata | file_name, Keywords, Description, Category, SubCategory, Channels, BitDepth, SampleRate, Duration, Library |

Drawn from the full PSE library: **1.2M+ sounds · 5,000+ hours · 650+
categories · 100% human-annotated · full rights owned by PSE.**

---

## Use cases the library supports

Speech recognition & voice AI · environmental sound recognition · active noise
cancellation & source separation · generative audio / text-to-sound · audio
classification & tagging · dynamic retrieval & RAG.

---

## Rights & provenance

- Full ownership of rights — cleanly licensable for commercial use
- Artists compensated; licensing revenue flows back to creators
- Affiliations: Fairly Trained · Dataset Providers Alliance · Human Artistry
  Campaign · Content Authenticity Initiative

---

## Going further

| You want | Path |
|---|---|
| A tailored subset for your use case | Email **data@prosoundeffects.com** for a category analysis |
| Non-commercial R&D at scale, with publication rights | **Research License** — $2,500/mo · $10K/yr · $25K buyout |
| Commercial / production use | Annual, Perpetual, or Revshare — custom GenAI / non-GenAI terms |
| Coverage we don't have off the shelf | Custom curation & bespoke recording |

Start: [prosoundeffects.com/data](https://prosoundeffects.com/data) ·
[book a call](https://hello.prosoundeffects.com/meetings/pse-licensing/meet-with-pse)

---

## Citation

See [`CITATION.cff`](./CITATION.cff), or:

```bibtex
@misc{prosoundeffects_aiml_sample,
  title  = {Pro Sound Effects --- AI/ML Sample Dataset},
  author = {{Pro Sound Effects}},
  year   = {2026},
  howpublished = {Hugging Face Hub},
  url    = {https://huggingface.co/datasets/ProSoundEffects/pse-audio-sfx-dataset}
}
```

## License

The **code** in this repo: MIT.
The **audio sample** on Hugging Face: non-commercial evaluation only (see the
dataset card's LICENSE). They are licensed separately.
