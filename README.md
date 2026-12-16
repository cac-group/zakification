# zakification

Face swap in one command: paste a reference face onto every face in a video,
a single image, or a folder of videos. Runs on CPU.

## Setup

```bash
pip install -r requirements.txt
ffmpeg          # must be on PATH (apt install ffmpeg / brew install ffmpeg)

mkdir -p ~/.insightface/models
curl -L -o ~/.insightface/models/inswapper_128.onnx \
  https://github.com/deepinsight/insightface/releases/download/model-zoo/inswapper_128.onnx
```

The face detector pack (`buffalo_l`) downloads itself on the first run, so the
first swap needs internet.

## Usage

```bash
# swap onto a video (output: video-swapped.mp4 next to the input)
python3 faceswap.py --input video.mp4

# swap onto a single image (output: photo-swapped.png)
python3 faceswap.py --input photo.png

# swap onto a folder of videos, concatenated in sorted filename order
python3 faceswap.py --input myfolder/          # -> myfolder-swapped.mp4

# choose the output path yourself
python3 faceswap.py --input video.mp4 --output out.mp4

# use your own reference face photos instead of this repo's defaults
python3 faceswap.py --refs me1.jpg me2.jpg me3.jpg --input video.mp4
```

The default reference face is the person in the `z1`-`z4` photos in this repo.
If you copy `faceswap.py` somewhere without them, the script fetches the four
defaults from this repo on first run.

Every face detected in the candidate is replaced; frames with no detected face
pass through unchanged. Keep `--refs` photos of one person only — multiple
photos of the same face give a more stable identity.

## Requirements

- **Python** 3.10 or newer (tested on 3.13).
- **CPU** 4+ cores recommended. 8 GB RAM.
- **Disk** about 2 GB: the swap model (529 MB), the detector pack (~280 MB,
  auto-downloaded), and the pip packages.
- **ffmpeg** on PATH (any version with libx264).
- **OS**: Linux and macOS work out of the box. On Windows, install Visual C++
  Build Tools first — the `insightface` pip package compiles native code.
- **GPU**: not used. The script pins the CPU provider; a GPU needs edits to
  `init_models`.

Performance on the reference machine (4-core CPU, 15 GB RAM): a 35-frame,
288×196 clip takes about 60 s (~2 frames/s). Cost scales with resolution and
the number of faces per frame.

## Notes

- `inswapper_128.onnx` is distributed by InsightFace for non-commercial
  research use. Check its license before any other use.
- The reference photos in this repo are of a real person. Only swap faces of
  people who have consented, and label the output as synthetic.
