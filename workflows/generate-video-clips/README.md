# Generate video clips from prompts and join them

Turns a short list of prompts into one video. Each prompt is a scene, and every
scene is generated on its own GPU at the same time; FFmpeg encodes each clip as
soon as its frames exist, and a last step joins the clips in the order the
prompts were given. The model writes frames, not video, so the encoding stays
with FFmpeg and the clips all share one codec and frame rate.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch this repository's scripts at `examples_ref` | `swaleio/git-clone` | `cpu-4` |
| Fetch the model | `swaleio/hf-download` | `cpu-4` |
| For each scene: generate its frames ([`generate_clip.py`](generate_clip.py)) | `swaleio/transformers` | `a100-1` each |
| For each scene: encode the frames into a clip | `swaleio/ffmpeg` | `cpu-4` each |
| Join the clips into one video | `swaleio/ffmpeg` | `cpu-4` |

**What stays one script:** generating a clip, which holds the pipeline on one
GPU from the first frame to the last.

Each clip gets its own seed, derived from `seed` and the scene's position, so a
run can be repeated scene by scene, and changing one prompt leaves the other
clips as they were. The joining step copies the clips without re-encoding, so
every scene has to be generated at the same size and frame rate.

The default model generates 480p and is the smallest of its family; a larger
one takes its place through `model`, as long as diffusers serves it with the
same pipeline.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` | Text-to-video model on the Hugging Face Hub. |
| `model_files` | the diffusers folders | Files of the model to download, as comma-separated glob patterns. |
| `scenes` | three prompts that follow a paper boat down a street | The prompts, as a JSON array; one GPU task generates each. |
| `negative_prompt` | a short list of faults to avoid | What the model should keep out of the clips. |
| `width`, `height` | `832`, `480` | Size of each clip, in pixels. |
| `frames` | `81` | Frames per clip, about five seconds at the default frame rate. |
| `steps` | `30` | Denoising steps per clip. |
| `guidance` | `5.0` | Guidance scale. |
| `fps` | `16` | Frame rate the clips are encoded at. |
| `seed` | `0` | Seed of the first clip; each later clip adds its position. |
| `examples_ref` | `main` | Branch, tag or full commit SHA of this repository whose scripts run. |

The download reads the secret `hf_token`.

## Output

On the workspace: every scene's frames in `frames/`, one MP4 per scene in
`clips/`, and the joined video in `video/story.mp4`.

## Licenses of the defaults

- Model: [Wan-AI/Wan2.1-T2V-1.3B-Diffusers](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers), Apache-2.0.
- Package the generation step installs: diffusers (Apache-2.0).
