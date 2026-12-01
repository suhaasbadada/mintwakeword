"""Bounded, data-only binary .wake v1 codec."""

import hashlib
import json
import struct
from dataclasses import dataclass
from numbers import Real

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
    if not isinstance(value, Real) or not 0 <= value <= MAX_DISTANCE:
        raise ValueError(f"threshold must be between 0 and {MAX_DISTANCE}")
    return float(value)


def check_template(template):
    if (not isinstance(template, np.ndarray) or template.ndim != 2
            or template.shape[1] != DIMS or template.dtype != np.int8
            or not MIN_FRAMES <= len(template) <= MAX_FRAMES):
        raise ValueError("invalid .wake template dimensions or dtype")
    if np.any(template == -128):
        raise ValueError("invalid .wake quantization")
    return template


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
        if len(meta) > MAX_METADATA:
            raise ValueError("invalid .wake metadata size")
        template = check_template(self.template)
        data = HEADER.pack(MAGIC, VERSION, DIMS, FRAME, HOP, len(template), RATE,
                           check_threshold(self.threshold)) + meta + template.tobytes()
        return data + hashlib.sha256(data).digest()

    @classmethod
    def load(cls, path):
        with open(path, "rb") as source:
            return cls._decode(source.read(MAX_BYTES + 1))

    @classmethod
    def _decode(cls, data):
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
        return cls(meta, check_template(template), check_threshold(threshold))
