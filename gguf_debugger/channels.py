"""Bounded half-open channel intervals on the contiguous output axis zero."""


def channel_ranges(values, width=None):
    if (not isinstance(values, (list, tuple)) or not 1 <= len(values) <= 32 or
            width is not None and (type(width) is not int or not 1 <= width <= 1048576)):
        raise ValueError("Use 1..32 ordered nonoverlapping channel intervals")
    result=[];previous=0
    for pair in values:
        if (not isinstance(pair, (list, tuple)) or len(pair)!=2 or
                any(type(v) is not int for v in pair) or not 0 <= pair[0] < pair[1] <= (width or 1048576) or
                pair[0] < previous):
            raise ValueError("Channel intervals must be ordered, disjoint [start,stop) within the output width")
        result.append(list(pair));previous=pair[1]
    return result
