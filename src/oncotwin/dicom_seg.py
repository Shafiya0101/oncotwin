"""Minimal DICOM SEG reader: turn a SEG object into a boolean mask on a CT grid.

Written with plain pydicom (no pydicom-seg, which pins an old NumPy).

`locate(ipp)` must map a physical point (ImagePositionPatient) to the
continuous voxel index (x, y, z) of the CT volume; with SimpleITK that is
`ct_image.TransformPhysicalPointToContinuousIndex`.
"""
from __future__ import annotations

import numpy as np


def _first(frame_group, shared_group, keyword):
    """Look for an attribute in the per-frame group, then in the shared group."""
    for g in (frame_group, shared_group):
        if g is not None and hasattr(g, keyword):
            return getattr(g, keyword)
    return None


def seg_to_mask(seg, ct_shape, locate, segment=None):
    """Return (mask[z, y, x] bool, info dict).

    seg       pydicom Dataset of a DICOM SEG (needs .pixel_array and
              PerFrameFunctionalGroupsSequence)
    ct_shape  (z, y, x) of the CT volume
    locate    callable: ImagePositionPatient -> (x, y, z) continuous index
    segment   segment number to keep; None = union of all segments
    """
    nz, ny, nx = ct_shape
    arr = np.asarray(seg.pixel_array)
    if arr.ndim == 2:
        arr = arr[None]
    frames = list(seg.PerFrameFunctionalGroupsSequence)
    shared_seq = getattr(seg, "SharedFunctionalGroupsSequence", None)
    shared = shared_seq[0] if shared_seq else None
    n_segments_declared = len(getattr(seg, "SegmentSequence", [])) or 1
    if len(frames) != arr.shape[0]:
        raise ValueError(f"{arr.shape[0]} pixel frames but {len(frames)} functional-group items")
    fractional = str(getattr(seg, "SegmentationType", "BINARY")).upper() == "FRACTIONAL"
    thresh = 0.5 * float(getattr(seg, "MaximumFractionalValue", 255)) if fractional else 0
    rows, cols = arr.shape[1], arr.shape[2]

    mask = np.zeros((nz, ny, nx), bool)
    used = skipped = 0
    segments_seen = set()
    for i, fg in enumerate(frames):
        sid = _first(fg, shared, "SegmentIdentificationSequence")
        if sid is not None:
            seg_no = int(sid[0].ReferencedSegmentNumber)
        elif n_segments_declared == 1:
            seg_no = 1  # a single segment: no per-frame identification needed
        else:
            raise ValueError("SEG has several segments but no SegmentIdentificationSequence")
        segments_seen.add(seg_no)
        if segment is not None and seg_no != segment:
            continue
        pps = _first(fg, shared, "PlanePositionSequence")
        if pps is None:
            keys = [e.keyword for e in fg] if hasattr(fg, "__iter__") else []
            raise ValueError(f"frame {i} has no PlanePositionSequence; its functional groups are: {keys}")
        ipp = [float(v) for v in pps[0].ImagePositionPatient]
        x, y, z = locate(ipp)
        zi, yi, xi = int(round(z)), int(round(y)), int(round(x))
        if not (0 <= zi < nz):
            skipped += 1
            continue
        y0, x0 = max(yi, 0), max(xi, 0)
        y1, x1 = min(yi + rows, ny), min(xi + cols, nx)
        if y1 <= y0 or x1 <= x0:
            skipped += 1
            continue
        frame = arr[i] > thresh
        mask[zi, y0:y1, x0:x1] |= frame[y0 - yi:y1 - yi, x0 - xi:x1 - xi]
        used += 1
    info = {"n_frames": len(frames), "frames_used": used, "frames_skipped": skipped,
            "segments": sorted(segments_seen)}
    return mask, info
