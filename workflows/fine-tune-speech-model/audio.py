"""Reads the rows of a speech dataset: the audio as samples, with its text.

The clips are WAV, which this reads without a decoder: it walks the file's
chunks, checks the format, and turns the samples into one channel of floats.
Both the training and the transcribing step read their rows through this.
"""

import struct

import numpy as np
import pyarrow.parquet as pq

SAMPLE_RATE = 16000
PCM, FLOAT = 1, 3


def samples_of(blob):
    data = bytes(blob)
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise SystemExit("A clip is not a WAV file")
    position, fmt = 12, None
    while position + 8 <= len(data):
        name, size = data[position:position + 4], struct.unpack("<I", data[position + 4:position + 8])[0]
        body = data[position + 8:position + 8 + size]
        if name == b"fmt ":
            fmt = struct.unpack("<HHIIHH", body[:16])
        elif name == b"data":
            break
        # Every chunk is padded to an even length.
        position += 8 + size + (size % 2)
    else:
        raise SystemExit("A clip holds no audio")
    if fmt is None:
        raise SystemExit("A clip says nothing about its format")

    encoding, channels, rate, _, _, bits = fmt
    if rate != SAMPLE_RATE:
        raise SystemExit(f"The clips must be {SAMPLE_RATE} Hz, this one is {rate} Hz")
    if encoding == FLOAT and bits == 32:
        samples = np.frombuffer(body, dtype="<f4").astype("float32")
    elif encoding == PCM and bits == 16:
        samples = np.frombuffer(body, dtype="<i2").astype("float32") / 32768.0
    else:
        raise SystemExit(f"A clip is {bits}-bit of kind {encoding}, which this example does not read")
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples


def rows_of(path, audio_column="audio", text_column="transcription"):
    table = pq.read_table(path, columns=["clip", audio_column, text_column])
    for row in table.to_pylist():
        yield {"clip": row["clip"], "audio": samples_of(row[audio_column]["bytes"]), "text": row[text_column]}
