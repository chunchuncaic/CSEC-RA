"""Annotated-frame subsampling for the forward (Sec.3.2) stage.

Action Genome annotates roughly one frame per second (32.5 images per test
video on average), while the decoder emits ~30 fps.  Running the temporal
memory over *every* decoded frame costs about 30x more compute than running
it over the annotated frames, and the extra frames carry no supervision
signal at all.

`select_annotated_frames` keeps only the frames that carry an
`annotation_index`, and prunes the object tracks and relation-slot
observations belonging to the dropped frames so that the graph stays
internally consistent.  Training and evaluation call it with the identical
protocol, therefore the inter-frame gap distribution seen by the memory is
the same in both -- mixing a 1 fps train sequence with a 30 fps test
sequence would silently change the recurrence statistics.
"""


def select_annotated_frames(graph):
    """Return a copy of `graph` restricted to its annotated frames."""
    frames = graph.get('frames', [])
    keep = {int(row['decode_index']) for row in frames
            if row.get('annotation_index') is not None}
    out = dict(graph)
    if not keep:
        out['frames'] = []
        out['relation_observations'] = []
        out['objects'] = []
        out['candidate_pairs'] = []
        out['frame_count'] = 0
        return out

    tracks = []
    for track in graph.get('objects', []):
        observations = [row for row in track.get('observations', [])
                        if int(row['decode_index']) in keep]
        if not observations:
            continue
        copy = dict(track)
        copy['observations'] = observations
        tracks.append(copy)

    out['frames'] = [row for row in frames
                     if int(row['decode_index']) in keep]
    out['relation_observations'] = [
        row for row in graph.get('relation_observations', [])
        if int(row['decode_index']) in keep]
    out['objects'] = tracks
    out['frame_count'] = len(out['frames'])
    return out
