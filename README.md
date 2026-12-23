# Music Video Generation Pipeline

## Main task: AI video generation
Turns an image into a moving video using **Wan 2.2 TI2V-5B** (a pretrained model from Alibaba), run locally through **ComfyUI**.

**Flow:** image + text prompt → Wan 2.2 → video clip

**Planned:** prompts built from song features, with clips chained into a full-length music video.

| File | Purpose | Status |
|---|---|---|
| `src/send_prompt.py` | Sends a prompt and image to ComfyUI's local API | Not yet tested |
| `src/long_video.py` | Chains clips and adds the song | Not yet tested |

One test clip (shark image to swimming video) was generated in the ComfyUI interface.

## Supporting work: audio-reactive visualizer
**This is not the main task.** The styles and visualizer code were only used for testing and to understand the process of audio visualization. The main task is AI video generation.

| File / folder | Purpose |
|---|---|
| `src/make_video.py` | Command-line tool to render a visualizer video |
| `src/visualizer/features.py` | Reads the feature CSV and prepares per-frame values |
| `src/visualizer/renderer.py` | Renders frames and adds audio with FFmpeg |
| `src/visualizer/styles/` | Visual styles: bars, circle pulse, heartbeat |

## Experiment: DCGAN
| File | Purpose |
|---|---|
| `src/gan/make_images.py` | Creates training images from the visualizer styles |
| `src/gan/train.py` | Trains a small DCGAN (64×64 images) |
| `src/visualizer/styles/gan.py` | Uses the trained generator as a style (needs PyTorch and `gan_output/generator.pt`) |

## Data and other scripts
| File / folder | Purpose |
|---|---|
| `audio/` | Input songs |
| `dataset/` | Audio features per song (CSV) |
| `track_id/` | Track IDs and song information |
| `src/extract_features.py` | Extracts audio features (check) |
| `src/dataset.py` | Dataset handling (check) |
| `src/track_store.py` | Track ID storage (check) |
| `src/summary.py` | Song summaries (check) |
| `src/main.py` | Main entry point (check) |

## Run the visualizer
Requires Python, FFmpeg, OpenCV, NumPy, pandas and the song's MP3 and CSV.

```powershell
python src\make_video.py
python src\make_video.py 2 --best --style bars
```

## Other files and folders
| File / folder | Purpose |
|---|---|
| `check_gpu.py` | Checks that PyTorch can use the GPU |
| `gan_images/` | Training images for the DCGAN |
| `gan_output/` | DCGAN sample images and trained model |
| `videos/` | Rendered visualizer videos |
| `.gitignore` | Lists files Git should not upload |# audio-feature-extraction