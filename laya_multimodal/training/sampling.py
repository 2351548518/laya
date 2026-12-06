"""Preserve the data mixture while spreading Box examples across optimizer batches."""
from __future__ import annotations

from ..models.grounding import SMALL_BOX_AREA, box_area


DECISION, EMPTY_BOX, POSITIVE_BOX, SMALL_BOX = range(4)


def box_batch_stratum(row):
    """Classify a normalized training row by the Box supervision it contains."""
    grounding = row.get("grounding")
    if grounding is None:
        return DECISION
    boxes = grounding["boxes"]
    if not boxes:
        return EMPTY_BOX
    if grounding["task"] == "single" and box_area(boxes[0]) < SMALL_BOX_AREA:
        return SMALL_BOX
    return POSITIVE_BOX


def box_stratified_order(strata, batch_size, rng):
    """Shuffle examples within each stratum and spread them without replacement."""
    buckets = ([], [], [], [])
    for index, stratum in enumerate(strata):
        buckets[stratum].append(index)
    for bucket in buckets:
        rng.shuffle(bucket)

    decisions, empty_boxes, positive_boxes, small_boxes = map(len, buckets)
    positive_count = positive_boxes + small_boxes
    box_count = empty_boxes + positive_count
    row_count = decisions + box_count
    box_denominator = max(1, box_count)
    positive_denominator = max(1, positive_count)
    row_phase = rng.randrange(max(1, row_count))
    box_phase = rng.randrange(box_denominator)
    positive_phase = rng.randrange(positive_denominator)

    order = []
    starts = (0, 0, 0, 0)
    for offset in range(0, row_count, batch_size):
        end = min(row_count, offset + batch_size)
        # Nested cumulative quotas keep Box, positive and small counts balanced, including the tail.
        # 累计配额依次分配 Box、正框和小框，最后一个批次也按比例分配。
        box_end = (end * box_count + row_phase) // row_count
        positive_end = (box_end * positive_count + box_phase) // box_denominator
        small_end = (positive_end * small_boxes + positive_phase) // positive_denominator
        ends = (end - box_end, box_end - positive_end, positive_end - small_end, small_end)
        batch = []
        for bucket, start, stop in zip(buckets, starts, ends, strict=True):
            batch.extend(bucket[start:stop])
        rng.shuffle(batch)
        order.extend(batch)
        starts = ends
    return order
