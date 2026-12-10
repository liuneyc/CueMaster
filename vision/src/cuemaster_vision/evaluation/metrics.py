"""Honest, denominator-carrying metrics for table-layout recognition."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ..types import BallPrediction, BoundingBox, CLASS_NAMES, LayoutPrediction


READABLE_LABELS = CLASS_NAMES[:-1]


@dataclass(frozen=True)
class MatchPair:
    truth_index: int
    prediction_index: int
    truth: BallPrediction
    prediction: BallPrediction
    center_distance: float


@dataclass(frozen=True)
class LayoutMatching:
    matches: tuple[MatchPair, ...]
    unmatched_truth_indices: tuple[int, ...]
    unmatched_prediction_indices: tuple[int, ...]


@dataclass
class _FlowEdge:
    to: int
    reverse_index: int
    capacity: int
    cost: float


def _require_positive(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")


def _distance(
    left: BallPrediction,
    right: BallPrediction,
    table_length_to_width_ratio: float,
) -> float:
    """Return physical distance as a fraction of table length."""

    return math.hypot(
        left.x - right.x,
        (left.y - right.y) / table_length_to_width_ratio,
    )


def _add_flow_edge(
    graph: list[list[_FlowEdge]], source: int, target: int, cost: float
) -> _FlowEdge:
    forward = _FlowEdge(target, len(graph[target]), 1, cost)
    reverse = _FlowEdge(source, len(graph[source]), 0, -cost)
    graph[source].append(forward)
    graph[target].append(reverse)
    return forward


def _optimal_geometry_pairs(
    truth: LayoutPrediction,
    prediction: LayoutPrediction,
    match_radius: float,
    table_length_to_width_ratio: float,
) -> list[tuple[int, int, float]]:
    """Return a maximum-cardinality, minimum-distance bipartite matching."""

    truth_count = len(truth.balls)
    prediction_count = len(prediction.balls)
    source = 0
    truth_offset = 1
    prediction_offset = truth_offset + truth_count
    sink = prediction_offset + prediction_count
    graph: list[list[_FlowEdge]] = [[] for _ in range(sink + 1)]
    for truth_index in range(truth_count):
        _add_flow_edge(graph, source, truth_offset + truth_index, 0.0)
    for prediction_index in range(prediction_count):
        _add_flow_edge(graph, prediction_offset + prediction_index, sink, 0.0)

    candidate_edges: list[tuple[int, int, float, _FlowEdge]] = []
    for truth_index, truth_ball in enumerate(truth.balls):
        for prediction_index, predicted_ball in enumerate(prediction.balls):
            distance = _distance(
                truth_ball, predicted_ball, table_length_to_width_ratio
            )
            if distance <= match_radius:
                edge = _add_flow_edge(
                    graph,
                    truth_offset + truth_index,
                    prediction_offset + prediction_index,
                    distance,
                )
                candidate_edges.append(
                    (truth_index, prediction_index, distance, edge)
                )

    # Successive shortest augmenting paths on the residual graph produce a
    # min-cost maximum flow. Bellman-Ford is small and dependency-free here:
    # nine-ball scenes have at most ten true balls.
    node_count = len(graph)
    while True:
        distances = [math.inf] * node_count
        previous: list[tuple[int, int] | None] = [None] * node_count
        distances[source] = 0.0
        for _ in range(node_count - 1):
            changed = False
            for node, edges in enumerate(graph):
                if not math.isfinite(distances[node]):
                    continue
                for edge_index, edge in enumerate(edges):
                    if edge.capacity <= 0 or edge.to == source:
                        continue
                    candidate = distances[node] + edge.cost
                    if candidate < distances[edge.to] - 1e-12:
                        distances[edge.to] = candidate
                        previous[edge.to] = (node, edge_index)
                        changed = True
            if not changed:
                break
        if previous[sink] is None:
            break
        node = sink
        while node != source:
            prior = previous[node]
            if prior is None:  # pragma: no cover - guarded by path construction
                raise RuntimeError("incomplete augmenting path")
            previous_node, edge_index = prior
            edge = graph[previous_node][edge_index]
            edge.capacity -= 1
            graph[node][edge.reverse_index].capacity += 1
            node = previous_node

    return [
        (truth_index, prediction_index, distance)
        for truth_index, prediction_index, distance, edge in candidate_edges
        if edge.capacity == 0
    ]


def match_layouts(
    truth: LayoutPrediction,
    prediction: LayoutPrediction,
    *,
    match_radius: float = 0.08,
    table_length_to_width_ratio: float = 2.0,
) -> LayoutMatching:
    """Match balls only by globally optimal geometry within ``match_radius``.

    Predicted identities are deliberately excluded from correspondence so a
    classifier cannot receive credit merely because its label was used to
    decide which physical ball it should be compared with.
    """

    _require_positive("match_radius", match_radius)
    _require_positive(
        "table_length_to_width_ratio", table_length_to_width_ratio
    )
    pairs = _optimal_geometry_pairs(
        truth,
        prediction,
        match_radius,
        table_length_to_width_ratio,
    )
    matched_truth = {truth_index for truth_index, _, _ in pairs}
    matched_predictions = {prediction_index for _, prediction_index, _ in pairs}
    matches = [
        MatchPair(
            truth_index,
            prediction_index,
            truth.balls[truth_index],
            prediction.balls[prediction_index],
            distance,
        )
        for truth_index, prediction_index, distance in pairs
    ]
    matches.sort(key=lambda pair: pair.truth_index)
    return LayoutMatching(
        matches=tuple(matches),
        unmatched_truth_indices=tuple(
            index for index in range(len(truth.balls)) if index not in matched_truth
        ),
        unmatched_prediction_indices=tuple(
            index
            for index in range(len(prediction.balls))
            if index not in matched_predictions
        ),
    )


def _classification_labels(
    truth: LayoutPrediction,
    prediction: LayoutPrediction,
    *,
    match_radius: float,
    table_length_to_width_ratio: float,
) -> tuple[list[str], list[str], int, int]:
    matching = match_layouts(
        truth,
        prediction,
        match_radius=match_radius,
        table_length_to_width_ratio=table_length_to_width_ratio,
    )
    prediction_by_truth = {
        pair.truth_index: pair.prediction.id for pair in matching.matches
    }
    true_labels: list[str] = []
    predicted_labels: list[str] = []
    excluded_unknown_truth_count = 0
    missed_readable_truth_count = 0
    for truth_index, truth_ball in enumerate(truth.balls):
        if truth_ball.id == "unknown":
            excluded_unknown_truth_count += 1
            continue
        true_labels.append(truth_ball.id)
        if truth_index not in prediction_by_truth:
            missed_readable_truth_count += 1
        predicted_labels.append(prediction_by_truth.get(truth_index, "unknown"))
    return (
        true_labels,
        predicted_labels,
        excluded_unknown_truth_count,
        missed_readable_truth_count,
    )


def _classification_metrics_from_labels(
    true_labels: Sequence[str],
    predicted_labels: Sequence[str],
    *,
    excluded_unknown_truth_count: int = 0,
    detected_unknown_count: int = 0,
    detected_ball_count: int = 0,
    missed_readable_truth_count: int = 0,
) -> dict[str, float | int | None]:
    if len(true_labels) != len(predicted_labels):
        raise ValueError("classification label sequences must have the same length")
    readable_count = len(true_labels)
    classes = list(READABLE_LABELS)
    f1_values: list[float] = []
    for label in classes:
        true_positive = sum(
            truth_label == label and predicted_label == label
            for truth_label, predicted_label in zip(true_labels, predicted_labels)
        )
        false_positive = sum(
            truth_label != label and predicted_label == label
            for truth_label, predicted_label in zip(true_labels, predicted_labels)
        )
        false_negative = sum(
            truth_label == label and predicted_label != label
            for truth_label, predicted_label in zip(true_labels, predicted_labels)
        )
        denominator = 2 * true_positive + false_positive + false_negative
        f1_values.append(2 * true_positive / denominator if denominator else 0.0)

    correct_count = sum(
        truth_label == predicted_label
        for truth_label, predicted_label in zip(true_labels, predicted_labels)
    )
    abstained_or_missed_count = sum(
        label == "unknown" for label in predicted_labels
    )
    return {
        "macro_f1": sum(f1_values) / len(f1_values) if f1_values else None,
        "macro_f1_class_count": len(f1_values),
        "readable_classes_with_truth_count": len(set(true_labels)),
        "top1_accuracy": correct_count / readable_count if readable_count else None,
        "top1_correct_count": correct_count,
        "readable_truth_count": readable_count,
        "unknown_rate": (
            detected_unknown_count / detected_ball_count
            if detected_ball_count
            else None
        ),
        "unknown_prediction_count": detected_unknown_count,
        "predicted_ball_count": detected_ball_count,
        "abstained_or_missed_count": abstained_or_missed_count,
        "missed_readable_truth_count": missed_readable_truth_count,
        "excluded_unknown_truth_count": excluded_unknown_truth_count,
    }


def classification_metrics(
    truth: LayoutPrediction,
    prediction: LayoutPrediction,
    *,
    match_radius: float = 0.08,
    table_length_to_width_ratio: float = 2.0,
) -> dict[str, float | int | None]:
    true_labels, predicted_labels, excluded, missed = _classification_labels(
        truth,
        prediction,
        match_radius=match_radius,
        table_length_to_width_ratio=table_length_to_width_ratio,
    )
    return _classification_metrics_from_labels(
        true_labels,
        predicted_labels,
        excluded_unknown_truth_count=excluded,
        detected_unknown_count=sum(ball.id == "unknown" for ball in prediction.balls),
        detected_ball_count=len(prediction.balls),
        missed_readable_truth_count=missed,
    )


def _bbox_iou(left: BoundingBox, right: BoundingBox) -> float:
    intersection_width = max(
        0.0, min(left.x_max, right.x_max) - max(left.x_min, right.x_min)
    )
    intersection_height = max(
        0.0, min(left.y_max, right.y_max) - max(left.y_min, right.y_min)
    )
    intersection = intersection_width * intersection_height
    union = left.width * left.height + right.width * right.height - intersection
    return intersection / union if union > 0 else 0.0


def detection_metrics(
    scenes: Sequence[tuple[LayoutPrediction, LayoutPrediction]],
    *,
    iou_threshold: float = 0.5,
) -> dict[str, float | int | None]:
    """Compute single-class detection precision, recall, and AP at one IoU."""

    if not math.isfinite(iou_threshold) or not 0.0 < iou_threshold <= 1.0:
        raise ValueError("iou_threshold must lie within (0, 1]")
    ground_truth_count = sum(len(truth.balls) for truth, _ in scenes)
    predictions = sorted(
        (
            (ball.detection_confidence, scene_index, prediction_index, ball)
            for scene_index, (_, predicted) in enumerate(scenes)
            for prediction_index, ball in enumerate(predicted.balls)
        ),
        key=lambda item: (-item[0], item[1], item[2]),
    )
    matched_truth: list[set[int]] = [set() for _ in scenes]
    outcomes: list[int] = []
    for _, scene_index, _, predicted_ball in predictions:
        truth = scenes[scene_index][0]
        candidates = [
            (_bbox_iou(predicted_ball.bbox, truth_ball.bbox), truth_index)
            for truth_index, truth_ball in enumerate(truth.balls)
            if truth_index not in matched_truth[scene_index]
        ]
        best_iou, best_truth_index = max(candidates, default=(0.0, -1))
        if best_iou >= iou_threshold:
            matched_truth[scene_index].add(best_truth_index)
            outcomes.append(1)
        else:
            outcomes.append(0)
    true_positive_count = sum(outcomes)
    prediction_count = len(predictions)
    false_positive_count = prediction_count - true_positive_count
    false_negative_count = ground_truth_count - true_positive_count

    ap50: float | None = None
    if ground_truth_count:
        recalls = [0.0]
        precisions = [1.0]
        cumulative_true = 0
        for index, outcome in enumerate(outcomes, start=1):
            cumulative_true += outcome
            recalls.append(cumulative_true / ground_truth_count)
            precisions.append(cumulative_true / index)
        recalls.append(1.0)
        precisions.append(0.0)
        for index in range(len(precisions) - 2, -1, -1):
            precisions[index] = max(precisions[index], precisions[index + 1])
        ap50 = sum(
            (recalls[index] - recalls[index - 1]) * precisions[index]
            for index in range(1, len(recalls))
            if recalls[index] != recalls[index - 1]
        )
    return {
        "iou_threshold": iou_threshold,
        "precision": (
            true_positive_count / prediction_count if prediction_count else None
        ),
        "recall": (
            true_positive_count / ground_truth_count if ground_truth_count else None
        ),
        "ap50": ap50,
        "true_positive_count": true_positive_count,
        "false_positive_count": false_positive_count,
        "false_negative_count": false_negative_count,
        "ground_truth_box_count": ground_truth_count,
        "prediction_box_count": prediction_count,
    }
def localization_metrics(
    truth: LayoutPrediction,
    prediction: LayoutPrediction,
    *,
    match_radius: float = 0.08,
    ball_radius_normalized: float = 0.02,
    table_length_to_width_ratio: float = 2.0,
) -> dict[str, float | int | None]:
    _require_positive("ball_radius_normalized", ball_radius_normalized)
    _require_positive(
        "table_length_to_width_ratio", table_length_to_width_ratio
    )
    matching = match_layouts(
        truth,
        prediction,
        match_radius=match_radius,
        table_length_to_width_ratio=table_length_to_width_ratio,
    )
    error_sum = sum(pair.center_distance for pair in matching.matches)
    matched_count = len(matching.matches)
    mean_error = error_sum / matched_count if matched_count else None
    return {
        "mean_center_error_normalized": mean_error,
        "center_error_sum_normalized": error_sum,
        "mean_center_error_ball_radii": (
            mean_error / ball_radius_normalized if mean_error is not None else None
        ),
        "ball_radius_normalized": ball_radius_normalized,
        "table_length_to_width_ratio": table_length_to_width_ratio,
        "matched_ball_count": matched_count,
        "truth_ball_count": len(truth.balls),
        "predicted_ball_count": len(prediction.balls),
        "missed_ball_count": len(matching.unmatched_truth_indices),
        "false_positive_ball_count": len(matching.unmatched_prediction_indices),
    }


def scene_metrics(
    truth: LayoutPrediction,
    prediction: LayoutPrediction,
    *,
    match_radius: float = 0.08,
    table_length_to_width_ratio: float = 2.0,
) -> dict[str, int]:
    """Score exactly the balls present in the scene annotation.

    Pocketed/absent balls require no placeholder in ground truth. A predicted
    ball with no annotation is therefore a false positive.
    """

    matching = match_layouts(
        truth,
        prediction,
        match_radius=match_radius,
        table_length_to_width_ratio=table_length_to_width_ratio,
    )
    identities_correct = all(
        pair.truth.id == pair.prediction.id for pair in matching.matches
    )
    exact = (
        not matching.unmatched_truth_indices
        and not matching.unmatched_prediction_indices
        and identities_correct
    )
    truth_identities = {ball.id for ball in truth.balls if ball.id != "unknown"}
    predicted_identities = {
        ball.id for ball in prediction.balls if ball.id != "unknown"
    }
    ball_count_exact = len(truth.balls) == len(prediction.balls)
    identity_set_exact = truth_identities == predicted_identities
    return {
        "exact_scene_success": int(exact),
        "exact_scene_success_count": int(exact),
        "scene_count": 1,
        "ball_count_exact_success": int(ball_count_exact),
        "ball_count_exact_success_count": int(ball_count_exact),
        "identity_set_exact_success": int(identity_set_exact),
        "identity_set_exact_success_count": int(identity_set_exact),
        "truth_ball_count": len(truth.balls),
        "predicted_ball_count": len(prediction.balls),
        "matched_ball_count": len(matching.matches),
        "missed_ball_count": len(matching.unmatched_truth_indices),
        "false_positive_ball_count": len(matching.unmatched_prediction_indices),
        "identity_error_count": sum(
            pair.truth.id != pair.prediction.id for pair in matching.matches
        ),
    }


def _ball_from_dict(payload: Mapping[str, Any]) -> BallPrediction:
    bbox_payload = payload.get("bbox") or {
        "x_min": 0.0,
        "y_min": 0.0,
        "x_max": 1.0,
        "y_max": 1.0,
    }
    return BallPrediction(
        id=str(payload["id"]),
        x=float(payload["x"]),
        y=float(payload["y"]),
        detection_confidence=float(payload.get("detection_confidence", 1.0)),
        classification_confidence=float(
            payload.get("classification_confidence", 1.0)
        ),
        bbox=BoundingBox(
            float(bbox_payload["x_min"]),
            float(bbox_payload["y_min"]),
            float(bbox_payload["x_max"]),
            float(bbox_payload["y_max"]),
        ),
    )


def _layout_payload_to_layout(layout_payload: Any) -> LayoutPrediction:
    if not isinstance(layout_payload, Mapping):
        raise ValueError("layout payload must be an object")
    balls_payload = layout_payload.get("balls")
    if not isinstance(balls_payload, list):
        raise ValueError("layout payload must contain a balls list")
    warnings_payload = layout_payload.get("warnings", [])
    if not isinstance(warnings_payload, list):
        raise ValueError("layout warnings must be a list")
    return LayoutPrediction(
        balls=tuple(_ball_from_dict(ball_payload) for ball_payload in balls_payload),
        warnings=tuple(str(warning) for warning in warnings_payload),
    )


def ground_truth_layout_from_payload(payload: Mapping[str, Any]) -> LayoutPrediction:
    """Load the canonical normalized ground-truth layout schema."""

    if "balls" not in payload:
        raise ValueError("ground truth must be a bare layout containing 'balls'")
    return _layout_payload_to_layout(payload)


def raw_prediction_from_payload(payload: Mapping[str, Any]) -> LayoutPrediction:
    """Load raw predictions only from a full recognition-result envelope."""

    required = {
        "schema_version",
        "coordinate_system",
        "image_size",
        "table_corners",
        "raw_prediction",
        "corrected_layout",
    }
    missing = sorted(required.difference(payload))
    if missing:
        raise ValueError(
            "prediction must be a full recognition envelope; missing: "
            + ", ".join(missing)
        )
    if payload["schema_version"] != "1.0":
        raise ValueError("prediction schema_version must be '1.0'")
    if payload["coordinate_system"] != "normalized_bottom_left":
        raise ValueError(
            "prediction coordinate_system must be 'normalized_bottom_left'"
        )
    image_size = payload["image_size"]
    if not isinstance(image_size, Mapping):
        raise ValueError("prediction image_size must be an object")
    try:
        image_width = int(image_size["width"])
        image_height = int(image_size["height"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("prediction image_size must contain integer width/height") from error
    if image_width <= 0 or image_height <= 0:
        raise ValueError("prediction image_size must be positive")
    corners = payload["table_corners"]
    corner_names = ("top_left", "top_right", "bottom_right", "bottom_left")
    if not isinstance(corners, Mapping) or any(name not in corners for name in corner_names):
        raise ValueError("prediction table_corners must contain TL/TR/BR/BL points")
    for name in corner_names:
        point = corners[name]
        if not isinstance(point, Mapping) or "x" not in point or "y" not in point:
            raise ValueError(f"prediction table corner {name} must contain x/y")
        try:
            x_value = float(point["x"])
            y_value = float(point["y"])
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"prediction table corner {name} x/y must be numeric"
            ) from error
        if not math.isfinite(x_value) or not math.isfinite(y_value):
            raise ValueError(f"prediction table corner {name} must be finite")
    return _layout_payload_to_layout(payload["raw_prediction"])


def layout_from_payload(
    payload: Mapping[str, Any],
    *,
    prediction_source: str = "raw_prediction",
) -> LayoutPrediction:
    """Backward-compatible raw loader that never permits corrected scoring."""

    if prediction_source != "raw_prediction":
        raise ValueError(
            "corrected layouts are not permitted as evaluation predictions; "
            "use prediction_source='raw_prediction'"
        )
    return raw_prediction_from_payload(payload)
