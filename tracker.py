from deep_sort_realtime.deepsort_tracker import DeepSort

tracker = DeepSort(
    max_age=30,
    n_init=3,
    nms_max_overlap=1.0
)


def update_tracker(detections, frame):

    tracks = []

    # DeepSORT format:
    # ([left, top, width, height], confidence, class_name)

    deepsort_detections = []

    for detection in detections:

        x1, y1, x2, y2 = detection["bbox"]

        width = x2 - x1
        height = y2 - y1

        deepsort_detections.append(
            (
                [x1, y1, width, height],
                detection["confidence"],
                detection["class_name"]
            )
        )

    # Update tracker
    results = tracker.update_tracks(
        deepsort_detections,
        frame=frame
    )

    for track in results:

        if not track.is_confirmed():
            continue

        track_id = track.track_id

        ltrb = track.to_ltrb()

        x1, y1, x2, y2 = map(int, ltrb)

        tracks.append({
            "id": track_id,
            "bbox": [x1, y1, x2, y2]
        })

    return tracks