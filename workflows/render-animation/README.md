# Render an animation across GPU tasks and encode it

Renders a Blender animation as a small render farm. A first step splits the
frame range into chunks and exports the list, and the run renders every chunk
at the same time, each on its own GPU with Cycles, all writing into one frame
sequence on the workspace. FFmpeg then encodes the frames into an H.264 MP4.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch the scene | `swaleio/http-request` | `cpu-4` |
| Split the frame range into `chunks` ranges, and export the list | `swaleio/python-3-13` | `cpu-4` |
| For each chunk: render its frames with Cycles on the GPU | `swaleio/blender-render-5-2` | `a100-1` each |
| Encode the frames into an MP4 | `swaleio/ffmpeg` | `cpu-4` |
| Push the video to a Swale repository, when `repository` is set | `swaleio/swale-push` | `cpu-4` |

Every step is its own task, and the chunks come from the run itself: change
`first_frame`, `last_frame` or `chunks` and the number of render tasks follows.
Frames render in any order, so the scene must animate without a simulation
cache, and it must hold everything it needs, with no external files. The render
uses the samples and resolution saved in the scene.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `scene_url` | the Mandelbrot Grow demo file | URL of the `.blend` file. |
| `first_frame` | `1` | First frame to render. |
| `last_frame` | `200` | Last frame to render. |
| `chunks` | `4` | Frame chunks; one GPU task renders each. |
| `fps` | `30` | Frame rate of the video. |
| `repository` | empty | Swale repository in the run's project to push the video to, tagged `latest`. |

The push reads the run's own account and project, and authenticates with the
workflow run token, so it needs no secret of yours.

## Output

The frames in `frames/` and the video in `video/animation.mp4`, on the
workspace.

## Licenses of the defaults

- Scene: [Mandelbrot Grow](https://www.blender.org/download/demo-files/) by Shahzod Boyhonov, from Blender's demo files, CC0.
