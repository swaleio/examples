"""Writes the master playlist a player reads first, from the renditions on disk.

Each rendition's own playlist gives its segment list; the segments' size over
their duration is the bandwidth a player budgets for, and the video stream's
profile and level make the codec string the playlist declares.
"""

import argparse
import os


def rendition(directory):
    # A segmented stream is reported once per segment, so the first value of each key is taken.
    stream = {}
    with open(os.path.join(directory, "info.txt")) as file:
        for line in file:
            key, _, value = line.strip().partition("=")
            if key and key not in stream:
                stream[key] = value
    width, height, profile, level = stream["width"], stream["height"], stream["profile"], stream["level"]
    seconds, size = 0.0, 0
    with open(os.path.join(directory, "stream.m3u8")) as playlist:
        for line in playlist:
            line = line.strip()
            if line.startswith("#EXTINF:"):
                seconds += float(line.split(":", 1)[1].rstrip(","))
            elif line and not line.startswith("#"):
                size += os.path.getsize(os.path.join(directory, line))
    if seconds == 0:
        raise SystemExit(f"{directory} holds no segments")
    # The codec string is the profile, the constraint byte and the level, as hexadecimal.
    profiles = {"Baseline": 0x42, "Constrained Baseline": 0x42, "Main": 0x4D, "High": 0x64}
    if profile not in profiles:
        raise SystemExit(f"{directory} was encoded as {profile}, which this example does not name in the playlist")
    codecs = f"avc1.{profiles[profile]:02x}00{int(level):02x},mp4a.40.2"
    return {"name": os.path.basename(directory), "width": int(width), "height": int(height),
            "bandwidth": round(size * 8 / seconds), "codecs": codecs, "seconds": seconds}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", required=True, help="Directory holding one subdirectory per rendition")
    parser.add_argument("--output", required=True, help="Master playlist to write")
    args = parser.parse_args()

    directories = sorted(entry.path for entry in os.scandir(args.package) if entry.is_dir())
    renditions = sorted((rendition(directory) for directory in directories), key=lambda each: each["bandwidth"])
    if not renditions:
        raise SystemExit(f"No rendition in {args.package}")

    lines = ["#EXTM3U", "#EXT-X-VERSION:7"]
    for each in renditions:
        lines.append(f'#EXT-X-STREAM-INF:BANDWIDTH={each["bandwidth"]},'
                     f'RESOLUTION={each["width"]}x{each["height"]},CODECS="{each["codecs"]}"')
        lines.append(f'{each["name"]}/stream.m3u8')
    with open(args.output, "w") as master:
        master.write("\n".join(lines) + "\n")

    print(f"{len(renditions)} renditions, {renditions[0]['seconds']:.1f} seconds each")
    for each in renditions:
        print(f"  {each['name']:>6}  {each['width']}x{each['height']}  "
              f"{each['bandwidth'] / 1000:.0f} kbit/s  {each['codecs']}")


if __name__ == "__main__":
    main()
