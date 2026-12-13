"""Bounded, exact product breakpoints outside the pinned Qwen2MoE router."""
import re

MODE = "post_router_live"
ROUTES = "ffn_moe_topk-"


def product_name(name):
    if not isinstance(name, str): return False
    match = re.fullmatch(r"ffn_moe_(?:up|gate|down)-(0|[1-9][0-9]{0,2})", name)
    return bool(match and int(match[1]) <= 255)


def filters(values):
    selected = [ROUTES] if values is None else values
    if (not isinstance(selected, (list, tuple)) or not 1 <= len(selected) <= 32 or
            any(value != ROUTES and not product_name(value) for value in selected)):
        raise ValueError("Live guard filters require ffn_moe_topk- or exact ffn_moe_up/gate/down-BLOCK names")
    return list(selected)


def breakpoints(values):
    if (not isinstance(values, (list, tuple)) or not 1 <= len(values) <= 32 or
            any(not product_name(value) for value in values)):
        raise ValueError("Live guard breakpoints require 1..32 exact ffn_moe_up/gate/down-BLOCK names")
    return list(values)


def defaults(model, points, selected):
    layers = model._meta_scalar("qwen2moe.block_count")
    if type(layers) is not int or not 1 <= layers <= 256:
        raise ValueError("Live guard needs a Qwen2MoE model with 1..256 blocks")
    points = breakpoints([f"ffn_moe_gate-{layers-1}"] if points is None else points)
    selected = filters(selected)
    if any(int(name.rsplit("-", 1)[1]) >= layers for name in points + [v for v in selected if v != ROUTES]):
        raise ValueError("Live guard product block is outside the model")
    return points, selected
