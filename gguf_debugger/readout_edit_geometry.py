"""Numerical preflight for a fixed-activation readout edit, without model I/O.

One SVD for all queries. Reports independent necessary norm bounds and checked
directions, not joint feasibility, stored weights, or semantic correctness.
"""
import math


def analyze_readout_edit_geometry(protected_activations, edit_activations,
                                  requested_logit_shifts, maximum_delta_l2):
    import numpy as np
    # Explicit lists keep ragged, complex, boolean and nonnumeric inputs out.
    matrices = (protected_activations, edit_activations)
    if any(not isinstance(m, list) or not m for m in matrices):
        raise ValueError('Nonempty explicit activation matrices required')
    width = len(protected_activations[0]) if isinstance(protected_activations[0], list) else 0
    if not 1 <= width <= 4096 or len(protected_activations) > 512 or len(edit_activations) > 16:
        raise ValueError('Bounds: width4096, protected512, edits16')
    if sum(len(m) for m in matrices)*width > 524288:
        raise ValueError('Activation cell budget exceeded')
    for matrix in matrices:
        for row in matrix:
            if (not isinstance(row, list) or len(row) != width or
                    any(type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 1e12 for v in row)):
                raise ValueError('Rectangular finite real activations <=1e12 required')
    if (not isinstance(requested_logit_shifts, list) or len(requested_logit_shifts) != len(edit_activations) or
            any(type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 1e6 for v in requested_logit_shifts)):
        raise ValueError('One finite signed shift <=1e6 per edit required')
    if type(maximum_delta_l2) not in (int, float) or not math.isfinite(maximum_delta_l2) or not 0 < maximum_delta_l2 <= 1e6:
        raise ValueError('Positive finite delta norm budget <=1e6 required')
    H = np.asarray(protected_activations, dtype=float)
    E = np.asarray(edit_activations, dtype=float)
    lengths = np.linalg.norm(H, axis=1)
    normalized = H[lengths > 0] / lengths[lengths > 0, None]
    if len(normalized):
        _, singular, basis = np.linalg.svd(normalized, full_matrices=False)
        keep = singular > singular[0]*1e-6
        Q = basis[keep]
    else:
        singular = np.array([], dtype=float)
        Q = np.empty((0, width))
    rows = []
    for query, shift in zip(E, requested_logit_shifts):
        residual = query.copy()
        for _ in range(2):
            residual -= (residual @ Q.T) @ Q
        available = float(np.linalg.norm(residual))
        norm = float(np.linalg.norm(query))
        usable = available > max(1e-12, norm*1e-10)
        direction = residual/available if usable else np.zeros(width)
        # A tiny residual is not a certificate that the true norm is infinite.
        lower_bound = abs(shift)/available if available else None
        required = abs(shift)/available if usable else (0. if shift == 0 else None)
        delta = residual*(shift/(available*available)) if usable else np.zeros(width)
        drift = float(np.max(np.abs(H @ delta)))
        achieved = float(query @ delta)
        fits = required is not None and required <= maximum_delta_l2
        checked = fits and drift <= .001 and abs(achieved-shift) <= 1e-6
        rows.append({
            'requested_logit_shift':shift, 'query_l2':norm,
            'outside_retained_protected_span_l2':available,
            'relative_available_direction':available/norm if norm else 0.,
            'necessary_norm_bound_exact_zero_protection':lower_bound,
            'independent_direction_delta_l2':required,
            'independent_direction_within_norm_budget':bool(fits),
            'checked_direction_protected_drift_max_abs':drift,
            'checked_direction_achieved_shift':achieved,
            'independent_fixed_activation_direction_passes':bool(checked),
            'unit_direction_protected_leak_max_abs':float(np.max(np.abs(H @ direction))),
            'budget_times_outside_span_l2':maximum_delta_l2*available,
        })
    return {
        'method':'readout_protected_span_preflight_v139', 'width':width,
        'protected_count':len(H), 'zero_protected_rows':int(np.count_nonzero(lengths == 0)),
        'edit_count':len(E), 'protected_rank':len(Q), 'retained_null_dimension':width-len(Q),
        'normalized_singular_values':singular.tolist(), 'rank_relative_threshold':1e-6,
        'maximum_delta_l2':maximum_delta_l2, 'independent_edits':rows,
        'joint_feasibility_proven':False, 'stored_dtype_feasibility_proven':False,
        'native_response_proven':False, 'semantic_correctness_proven':False,
        'weights_returned':False, 'model_files_read_or_written':False,
        'scope':'Supplied arrays only; no native provenance certification. Each query is independent, not a joint edit. Necessary norm bounds apply to exact-zero protection; checked directions separately measure raw finite-precision protected drift <=.001 and shift residual <=1e-6. Truncated SVD directions can leak into dropped singular directions. No guarantee for unseen activations, stored F16/F32 rounding, changed upstream states or complete replies.'}


def serve():
    from typing import Any
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations
    server = FastMCP('gguf-debugger-readout-edit-geometry-experimental')

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False,
                                            idempotentHint=True, openWorldHint=False))
    def model_analyze_readout_edit_geometry(protected_activations:list[list[float]],
                                           edit_activations:list[list[float]],
                                           requested_logit_shifts:list[float],
                                           maximum_delta_l2:float=10.) -> dict[str, Any]:
        """Analyze supplied final activations before editing one output row. One normalized SVD, protected<=512, edits<=16,width<=4096,cells<=524288. Signed logit shifts; necessary norm bounds for exact-zero protection and independently checked approximate directions. No model/file I/O, weights, provenance certification, joint feasibility, quantization or native/semantic success claim. Requires numerics optional dependency. Standalone experimental server, not main MCP."""
        return analyze_readout_edit_geometry(protected_activations, edit_activations,
                                             requested_logit_shifts, maximum_delta_l2)
    server.run(transport='stdio')


if __name__ == '__main__':
    serve()
