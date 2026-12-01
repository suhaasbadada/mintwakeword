"""Bounded, data-only binary .wake v1 codec."""

import hashlib
import json
import struct
from dataclasses import dataclass

import numpy as np

from .audio import DIMS, FRAME, HOP, RATE

HEADER = struct.Struct("<4sBBHHHId")
MAGIC = b"MWAK"
VERSION = 1
MAX_METADATA = 1024
MIN_FRAMES = 20
MAX_FRAMES = 300
MAX_BYTES = HEADER.size + MAX_METADATA + MAX_FRAMES * DIMS + 32
MAX_DISTANCE = 254 ** 2 / 64
METADATA_FIELDS = {"phrase", "locale", "phones", "generator"}


def check_threshold(value):
    if not 0 <= value <= MAX_DISTANCE:
        raise ValueError(f"threshold must be between 0 and {MAX_DISTANCE}")
    return value


def _metadata_object(pairs):
    meta = dict(pairs)
    if (len(pairs) != len(METADATA_FIELDS) or meta.keys() != METADATA_FIELDS
            or not all(isinstance(value, str) for value in meta.values())
            or not meta["phrase"].strip() or meta["locale"] != "en-US"):
        raise ValueError("invalid .wake metadata")
    for value in meta.values():
        value.encode("utf-8")
    return meta


def _decode_metadata(data):
    try:
        meta = json.loads(data.decode("utf-8"), object_pairs_hook=_metadata_object)
    except RecursionError as error:
        raise ValueError("invalid .wake metadata") from error
    if not isinstance(meta, dict):
        raise ValueError("invalid .wake metadata")
    return meta


@dataclass(frozen=True)
class Wake:
    metadata: dict
    template: np.ndarray
    threshold: float

    def encode(self):
        if not isinstance(self.metadata, dict):
            raise ValueError("invalid .wake metadata")
        fields = _metadata_object(self.metadata.items())
        meta = json.dumps(fields, sort_keys=True, ensure_ascii=False,
                          separators=(",", ":")).encode("utf-8")
        count = len(self.template)
        if (self.template.shape != (count, DIMS) or self.template.dtype != np.int8
                or not MIN_FRAMES <= count <= MAX_FRAMES or len(meta) > MAX_METADATA
                or np.any(self.template == -128)):
            raise ValueError("invalid template dimensions or metadata size")
        data = HEADER.pack(MAGIC, VERSION, DIMS, FRAME, HOP, count, RATE,
                           check_threshold(self.threshold)) + meta + self.template.tobytes()
        return data + hashlib.sha256(data).digest()

    @classmethod
    def load(cls, path):
        with open(path, "rb") as source:
            data = source.read(MAX_BYTES + 1)
        if not HEADER.size + 32 <= len(data) <= MAX_BYTES:
            raise ValueError("invalid .wake size")
        magic, version, dims, frame, hop, count, rate, threshold = HEADER.unpack_from(data)
        if (magic, version, dims, frame, hop, rate) != (MAGIC, VERSION, DIMS, FRAME, HOP, RATE):
            raise ValueError("unsupported .wake header or feature parameters")
        end = len(data) - 32
        meta_end = end - count * dims
        if not (MIN_FRAMES <= count <= MAX_FRAMES and 0 < meta_end - HEADER.size <= MAX_METADATA):
            raise ValueError("invalid .wake dimensions")
        if hashlib.sha256(data[:end]).digest() != data[end:]:
            raise ValueError(".wake checksum mismatch")
        meta = _decode_metadata(data[HEADER.size:meta_end])
        template = np.frombuffer(data[meta_end:end], np.int8).reshape(count, dims)
        if np.any(template == -128):
            raise ValueError("invalid .wake quantization")
        return cls(meta, template, check_threshold(threshold))
