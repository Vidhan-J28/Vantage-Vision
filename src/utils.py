from collections import defaultdict


def get_class_freq(data):
    """Return the detected labels and available count limits for each label."""
    frequencies = defaultdict(set)
    for item in data:
        for label, count in item["class_counts"].items():
            frequencies[label].add(count)
    return sorted(frequencies), {label: sorted(counts) for label, counts in frequencies.items()}


def matches_classes(counts, params, excluded):
    if any(counts.get(label, 0) > 0 for label in excluded):
        return False
    if not params["selected_ones"]:
        return True

    def matches(label):
        count = counts.get(label, 0)
        limit = params["maxcnt"].get(label, "None")
        return count > 0 and (limit == "None" or count <= int(limit))

    combine = all if params["mode"] == "All of the selected ones" else any
    return combine(matches(label) for label in params["selected_ones"])
