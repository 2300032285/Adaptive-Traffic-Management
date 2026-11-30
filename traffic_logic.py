"""
traffic_logic.py

Pure calculation functions: vehicle counts -> density label -> weighted
demand -> adaptive green time. No OpenCV or video code lives here, which
keeps the "traffic engineering" logic easy to read and test on its own.
"""

import config


def get_density(count):
    """Map a raw vehicle count to a density label using config thresholds."""
    if count < config.DENSITY_LOW_MAX:
        return "LOW"
    elif count < config.DENSITY_MEDIUM_MAX:
        return "MEDIUM"
    else:
        return "HIGH"


def get_weighted_demand(class_counts):
    """
    class_counts: dict like {"car": 5, "motorcycle": 3, "bus": 1, "truck": 0}
    Returns: Sum(count * weight) for that lane.
    """
    demand = 0
    for vehicle_type, count in class_counts.items():
        weight = config.VEHICLE_WEIGHTS.get(vehicle_type, 1)
        demand += count * weight
    return demand


def get_adaptive_green_times(lane_demands):
    """
    lane_demands: dict {lane_name: weighted_demand}

    Distributes green time proportionally to each lane's share of total
    demand, then clamps every lane into [MIN_GREEN_TIME, MAX_GREEN_TIME].

    Returns: dict {lane_name: green_seconds (int)}
    """
    total_demand = sum(lane_demands.values())
    green_times = {}

    if total_demand == 0:
        # No vehicles anywhere -> give everyone the minimum.
        for lane in lane_demands:
            green_times[lane] = config.MIN_GREEN_TIME
        return green_times

    num_lanes = len(lane_demands)
    average_share = 1 / num_lanes  # the share a perfectly "average" lane would have

    for lane, demand in lane_demands.items():
        share = demand / total_demand          # this lane's fraction of total demand
        normalized = share / average_share     # 1.0 = exactly average, >1 = busier than average

        # A lane at average demand gets the midpoint of the range; busier
        # lanes are pushed toward MAX_GREEN_TIME, quieter ones toward MIN_GREEN_TIME.
        raw_time = normalized * ((config.MIN_GREEN_TIME + config.MAX_GREEN_TIME) / 2)

        scaled = min(raw_time, config.MAX_GREEN_TIME)
        scaled = max(scaled, config.MIN_GREEN_TIME)
        green_times[lane] = int(round(scaled))

    return green_times


def get_priority_lane(lane_demands):
    """Return the lane name with the highest weighted demand."""
    if not lane_demands:
        return None
    return max(lane_demands, key=lane_demands.get)
