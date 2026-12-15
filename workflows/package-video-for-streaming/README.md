# Package a video for adaptive streaming

Prepares one video for players that switch quality as the network allows. A
first task cuts the source to length, reads its height and frame rate, and
chooses which renditions are worth making; each rendition is then encoded on
its own task as HLS segments; and a last task writes the master playlist a
player reads first.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch this repository's scripts at `examples_ref` | `swaleio/git-clone` | `cpu-4` |
| Cut the source, choose the renditions and export the list | `swaleio/ffmpeg` | `cpu-4` |
| For each rendition: encode and segment it | `swaleio/ffmpeg` | `cpu-4` each |
| Write the master playlist ([`master_playlist.py`](master_playlist.py)) | `swaleio/python-3-13` | `cpu-4` |
| Push the package to a Swale repository, when `repository` is set | `swaleio/swale-push` | `cpu-4` |

Every step is its own task, and the renditions come from the source: a 720p
file gets 720, 480 and 360, and nothing is upscaled. The number of encoding
tasks follows from that list.

**Why the segments line up.** Every rendition is encoded with a keyframe every
half segment and segments of the same length, so each one starts at a keyframe
at the same moment in every rendition. That is what lets a player move between
renditions mid-stream without a gap.

**What the master playlist says.** For each rendition it carries the measured
bandwidth, taken from the segments' size over their duration, the resolution,
and the codecs, worked out from the encoded profile and level. A player reads
those to pick a rendition before it has fetched a single segment.

The whole job runs on CPUs.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `video_url` | Tears of Steel, 720p | URL or workspace path of the source; anything FFmpeg reads. |
| `seconds` | `120` | Seconds taken from the start of the source. |
| `heights` | `["1080", "720", "480", "360"]` | Rendition heights to try; those above the source's are left out. |
| `segment_seconds` | `4` | Length of each segment. |
| `repository` | empty | Swale repository in the run's project to push the package to, tagged `latest`. |
| `examples_ref` | `main` | Branch, tag or full commit SHA of this repository whose scripts run. |

The push uses the run's own account and project with the workflow run token, so
it needs no secret of yours.

## Output

`package/` on the workspace: one directory per rendition, each with its
segments and its own playlist, and `master.m3u8` beside them. Point a player at
`master.m3u8` to watch it.

## Licenses of the defaults

- Video: [Tears of Steel](https://mango.blender.org/about/), (CC) Blender Foundation, CC BY 3.0.
