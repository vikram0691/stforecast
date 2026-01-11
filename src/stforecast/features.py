from window_ops.rolling import rolling_mean, rolling_max, rolling_min

# Registry mapping string names to compiled window functions
TRANSFORM_REGISTRY = {
    "rolling_mean_3": lambda x: rolling_mean(x, window_size=3),
    "rolling_max_3": lambda x: rolling_max(x, window_size=3),
    "rolling_min_3": lambda x: rolling_min(x, window_size=3),
}


def build_lag_transforms(config_dict: dict):
    """Parses config strings into MLForecast-compatible functions."""
    transforms = {}
    for lag, func_names in config_dict.items():
        transforms[lag] = []
        for name in func_names:
            if name in TRANSFORM_REGISTRY:
                transforms[lag].append(TRANSFORM_REGISTRY[name])
    return transforms
