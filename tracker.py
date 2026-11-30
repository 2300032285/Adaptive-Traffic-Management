"""
tracker.py

A small centroid tracker. Nothing fancy — this is intentionally simple so it
reads like a student project, not a production MOT (multi-object tracking)
system. Its only job is: "has this detection already been counted?"

Each tracked object gets a stable integer ID. As long as its centroid keeps
appearing near where we last saw it, it keeps the same ID. Once an ID has
been counted for its lane, it is never counted again.
"""

import numpy as np


class CentroidTracker:
    def __init__(self, max_disappeared=15, max_distance=60):
        self.next_object_id = 0
        # object_id -> (centroid, label)
        self.objects = {}
        # object_id -> number of consecutive frames it has not been seen
        self.disappeared = {}
        # object_id -> lane name it was already counted under (or None)
        self.counted_lane = {}

        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def _register(self, centroid, label):
        object_id = self.next_object_id
        self.objects[object_id] = (centroid, label)
        self.disappeared[object_id] = 0
        self.counted_lane[object_id] = None
        self.next_object_id += 1
        return object_id

    def _deregister(self, object_id):
        del self.objects[object_id]
        del self.disappeared[object_id]
        del self.counted_lane[object_id]

    def update(self, detections):
        """
        detections: list of (centroid_xy, label) for the current frame.

        Returns: dict object_id -> (centroid_xy, label) for objects that are
        currently visible in this frame (so the caller can match them to lanes).
        """
        if len(detections) == 0:
            # nothing detected this frame -> age out existing tracks
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self._deregister(object_id)
            return {}

        input_centroids = np.array([d[0] for d in detections])
        input_labels = [d[1] for d in detections]

        if len(self.objects) == 0:
            visible = {}
            for i in range(len(input_centroids)):
                oid = self._register(input_centroids[i], input_labels[i])
                visible[oid] = (input_centroids[i], input_labels[i])
            return visible

        object_ids = list(self.objects.keys())
        object_centroids = np.array([self.objects[oid][0] for oid in object_ids])

        # distance matrix: existing tracks x new detections
        distances = np.linalg.norm(
            object_centroids[:, np.newaxis] - input_centroids[np.newaxis, :], axis=2
        )

        # greedy matching: smallest distances first
        rows = distances.min(axis=1).argsort()
        cols = distances.argmin(axis=1)[rows]

        used_rows, used_cols = set(), set()
        visible = {}

        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue
            if distances[row, col] > self.max_distance:
                continue

            object_id = object_ids[row]
            self.objects[object_id] = (input_centroids[col], input_labels[col])
            self.disappeared[object_id] = 0
            visible[object_id] = (input_centroids[col], input_labels[col])

            used_rows.add(row)
            used_cols.add(col)

        unused_rows = set(range(distances.shape[0])) - used_rows
        unused_cols = set(range(distances.shape[1])) - used_cols

        # tracks that disappeared this frame
        for row in unused_rows:
            object_id = object_ids[row]
            self.disappeared[object_id] += 1
            if self.disappeared[object_id] > self.max_disappeared:
                self._deregister(object_id)

        # brand-new detections
        for col in unused_cols:
            oid = self._register(input_centroids[col], input_labels[col])
            visible[oid] = (input_centroids[col], input_labels[col])

        return visible

    def mark_counted(self, object_id, lane_name):
        self.counted_lane[object_id] = lane_name

    def already_counted(self, object_id):
        return self.counted_lane.get(object_id) is not None
