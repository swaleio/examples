# Follow named objects through a video

Name the things you want followed, in plain words, and the run finds them on
the video's first frame and keeps hold of them from frame to frame. One model
turns the words into boxes; a second takes those boxes and returns a mask per
object per frame. FFmpeg writes a video with the masks drawn on, and a table
says where each object was and for how long.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch this repository's scripts at `examples_ref` | `swaleio/git-clone` | `cpu-4` |
| Fetch the detector, and the tracker, in parallel | `swaleio/hf-download` | `cpu-4` |
| Take the frames to follow | `swaleio/ffmpeg` | `cpu-4` |
| Find the objects and follow them ([`track.py`](track.py)) | `swaleio/transformers` | `a100-1` |
| Encode the drawn frames into a video | `swaleio/ffmpeg` | `cpu-4` |
| Summarize what was followed, write Parquet | `swaleio/duckdb` | `cpu-4` |

**What stays one script:** the tracking, where the two models meet. The first
reads the words and boxes what it finds on the first frame only; the second is
given those boxes and never sees the words.

**One shot at a time.** A tracker follows what it was shown on the first frame,
so a cut in the middle loses it. `start` and `seconds` take one continuous
shot; the defaults take two dragons in flight from the trailer. The frame rate
and width are inputs because memory grows with both.

**What comes out per frame**: each object's mask size, the share of the frame it
covers, and the box its mask sits in. An object that leaves the shot keeps its
row with no pixels, so the summary can say when it was last seen.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `video_url` | the Sintel trailer | URL or workspace path of the video. |
| `start`, `seconds` | `25.9`, `1.5` | The stretch to follow; it should be one continuous shot. |
| `fps` | `12` | Frames taken from each second, and the rate of the video written out. |
| `width` | `640` | Width the frames are scaled to. |
| `objects` | `a dragon.` | What to look for, in lower case, each ending in a dot. |
| `box_threshold` | `0.3` | How sure the detector must be to keep a box. |
| `max_objects` | `4` | Most objects to follow, the highest scoring first. |
| `detector` | `IDEA-Research/grounding-dino-tiny` | Model that turns names into boxes. |
| `tracker` | `facebook/sam2.1-hiera-base-plus` | Model that follows the objects. |
| `examples_ref` | `main` | Branch, tag or full commit SHA of this repository whose scripts run. |

The downloads read the secret `hf_token`.

## Output

On the workspace: the frames in `frames/`, the drawn frames in `overlays/`,
the video in `video/tracked.mp4`, and `tracks.parquet` with a row per object
per frame. The per-object summary is in the last step's log.

## Licenses of the defaults

- Detector: [IDEA-Research/grounding-dino-tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny), Apache-2.0.
- Tracker: [facebook/sam2.1-hiera-base-plus](https://huggingface.co/facebook/sam2.1-hiera-base-plus), Apache-2.0.
- Video: the [Sintel](https://durian.blender.org) trailer, © Blender Foundation, CC BY 3.0.
