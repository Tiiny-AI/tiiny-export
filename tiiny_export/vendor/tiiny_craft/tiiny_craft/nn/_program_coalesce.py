"""Periodic loop coalescing over recorded @program dataflow call graphs."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from ._program_ir import _merge_stages, _RecordedAssemble, _RecordedCall


_MAX_COALESCE_PERIOD = 8


@dataclass(frozen=True)
class _CoalescedLoop:
    steps: int
    calls: tuple[_RecordedCall, ...]
    # Maps final iteration output names -> canonical output names used after the loop.
    exit_renames: Mapping[str, str]


def _try_fold_loop(
    calls: Sequence[_RecordedCall],
    start: int,
    period: int,
    *,
    external_uses_after: Callable[[int], set[str]],
    pre_defined: set[str],
) -> tuple[int, _CoalescedLoop] | None:
    """Try to fold maximal R >= 2 repetitions of `period` calls starting at `start`."""
    total = len(calls)
    max_reps = (total - start) // period
    if max_reps < 2:
        return None

    # Find maximum structural repetition count R >= 2.
    template = calls[start : start + period]
    reps = 1
    while reps < max_reps:
        chunk = calls[start + reps * period : start + (reps + 1) * period]
        if any(
            c.specialization != t.specialization
            or len(c.input_names) != len(t.input_names)
            or len(c.output_names) != len(t.output_names)
            for c, t in zip(chunk, template, strict=True)
        ):
            break
        reps += 1
    if reps < 2:
        return None

    # Shrink R until wire isomorphism & escape checks hold (or fail if R < 2).
    for r_count in range(reps, 1, -1):
        end = start + r_count * period
        post_uses = external_uses_after(end)
        iters = [calls[start + r * period : start + (r + 1) * period] for r in range(r_count)]

        # Producer map per iteration: value_name -> (r, p, out_idx).
        prod_map: dict[str, tuple[int, int, int]] = {}
        for r, chunk in enumerate(iters):
            for p, call in enumerate(chunk):
                for out_idx, out_name in enumerate(call.output_names):
                    prod_map[out_name] = (r, p, out_idx)

        # Escape check: outputs from iterations 0..R-2 must never be used after the loop.
        if any(
            out_name in post_uses
            for r in range(r_count - 1)
            for call in iters[r]
            for out_name in call.output_names
        ):
            continue

        # Classify every operand slot (p, arg_idx) consistently across all r in 0..R-1.
        valid = True
        invariant_vars: set[str] = set()
        # carried_producer[(p_prod, out_idx)] = initial_var_name
        carried_producer: dict[tuple[int, int], str] = {}
        carried_init_owner: dict[str, tuple[int, int]] = {}
        # slot_role[(p, arg_idx)] = ("inv", name) | ("intra", p_prev, out_idx) | ("carry", p_prod, out_idx, init_name)
        slot_role: dict[tuple[int, int], tuple[Any, ...]] = {}

        for p in range(period):
            arity = len(iters[0][p].input_names)
            for a in range(arity):
                v0 = iters[0][p].input_names[a]
                v1 = iters[1][p].input_names[a]
                # Case 1: loop-invariant (same pre-loop variable on every iteration)
                if v0 in pre_defined and all(iters[r][p].input_names[a] == v0 for r in range(r_count)):
                    invariant_vars.add(v0)
                    slot_role[(p, a)] = ("inv", v0)
                    continue
                # Case 2: intra-iteration edge (produced by same earlier (p_prev, out_idx) in same iter r)
                info0 = prod_map.get(v0)
                if info0 is not None and info0[0] == 0 and info0[1] < p:
                    _, p_prev, out_idx = info0
                    if all(
                        prod_map.get(iters[r][p].input_names[a]) == (r, p_prev, out_idx) for r in range(r_count)
                    ):
                        slot_role[(p, a)] = ("intra", p_prev, out_idx)
                        continue
                # Case 3: loop-carried edge (iter 0 reads pre-loop v0; iter r>=1 reads (r-1, p_prod, out_idx))
                info1 = prod_map.get(v1)
                if v0 in pre_defined and info1 is not None and info1[0] == 0:
                    _, p_prod, out_idx = info1
                    if all(
                        prod_map.get(iters[r][p].input_names[a]) == (r - 1, p_prod, out_idx)
                        for r in range(1, r_count)
                    ):
                        prev_init = carried_producer.get((p_prod, out_idx))
                        if prev_init is not None and prev_init != v0:
                            valid = False
                            break
                        prev_prod = carried_init_owner.get(v0)
                        if prev_prod is not None and prev_prod != (p_prod, out_idx):
                            valid = False
                            break
                        carried_producer[(p_prod, out_idx)] = v0
                        carried_init_owner[v0] = (p_prod, out_idx)
                        slot_role[(p, a)] = ("carry", p_prod, out_idx, v0)
                        continue
                valid = False
                break
            if not valid:
                break

        if not valid:
            continue

        # A loop-carried initial variable gets overwritten in FlowFrame during the loop,
        # so it must not also be read as a loop-invariant input, read after the loop,
        # or read as a carried value by a call scheduled after its producer in the same iteration.
        carried_inits = set(carried_init_owner)
        if carried_inits & (invariant_vars | post_uses):
            continue
        if any(role[0] == "carry" and p > role[1] for (p, _), role in slot_role.items()):
            continue

        # Assign canonical output names inside the loop body.
        # Carried outputs write directly back to their initial variable name;
        # non-carried outputs keep the final iteration's output name so post-loop uses match directly.
        out_name_for: dict[tuple[int, int], str] = {}
        exit_renames: dict[str, str] = {}
        for p in range(period):
            for out_idx, final_name in enumerate(iters[-1][p].output_names):
                if (p, out_idx) in carried_producer:
                    canonical = carried_producer[(p, out_idx)]
                    out_name_for[(p, out_idx)] = canonical
                    exit_renames[final_name] = canonical
                else:
                    out_name_for[(p, out_idx)] = final_name

        # Build merged FlowLoop body calls.
        merged_calls: list[_RecordedCall] = []
        for p in range(period):
            stage_group = [iters[r][p] for r in range(r_count)]
            merged_stage, merged_inputs = _merge_stages(stage_group)
            in_names: list[str] = []
            for a in range(len(iters[0][p].input_names)):
                role = slot_role[(p, a)]
                if role[0] == "inv":
                    in_names.append(role[1])
                elif role[0] == "intra":
                    in_names.append(out_name_for[(role[1], role[2])])
                else:
                    in_names.append(role[3])
            out_names = tuple(out_name_for[(p, o)] for o in range(len(iters[0][p].output_names)))
            merged_calls.append(
                _RecordedCall(
                    stage=merged_stage,
                    stage_inputs=merged_inputs,
                    specialization=iters[0][p].specialization,
                    input_names=tuple(in_names),
                    output_names=out_names,
                    stage_name=iters[0][p].stage_name,
                )
            )
        return r_count, _CoalescedLoop(r_count, tuple(merged_calls), exit_renames)
    return None


def _coalesce_dataflow_body(
    calls: list[_RecordedCall],
    initial_defined: set[str],
    return_names: tuple[str, ...],
    assemblies: list[_RecordedAssemble],
) -> tuple[list[_RecordedCall | _CoalescedLoop], dict[str, str]]:
    """Greedily fold consecutive repeating calls or periodic call groups into device loops."""
    assemble_uses = {p for asm in assemblies for p in asm.part_names}

    # Precompute suffix use sets for O(1) escape checks.
    suffix_uses: list[set[str]] = [set() for _ in range(len(calls) + 1)]
    suffix_uses[len(calls)] = set(return_names) | assemble_uses
    for idx in range(len(calls) - 1, -1, -1):
        suffix_uses[idx] = suffix_uses[idx + 1] | set(calls[idx].input_names)

    body: list[_RecordedCall | _CoalescedLoop] = []
    defined = set(initial_defined)
    renames: dict[str, str] = {}

    def apply_renames(names: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(renames.get(n, n) for n in names)

    cursor = 0
    total = len(calls)
    while cursor < total:
        # Apply any renames from earlier loops to upcoming calls lazily by creating a local view.
        best: tuple[int, int, _CoalescedLoop] | None = None
        max_period = min(_MAX_COALESCE_PERIOD, (total - cursor) // 2)
        if max_period >= 1:
            # Resolve input names in the remaining slice so carried values from earlier loops are visible.
            resolved_tail = (
                [replace(c, input_names=apply_renames(c.input_names)) for c in calls[cursor:]]
                if renames
                else calls[cursor:]
            )
            for period in range(1, max_period + 1):
                folded = _try_fold_loop(
                    resolved_tail,
                    0,
                    period,
                    external_uses_after=lambda rel_end: (
                        {renames.get(n, n) for n in suffix_uses[cursor + rel_end]}
                        if renames
                        else suffix_uses[cursor + rel_end]
                    ),
                    pre_defined=defined,
                )
                if folded is not None:
                    reps, loop_node = folded
                    gain = (reps - 1) * period
                    if best is None or gain > best[0]:
                        best = (gain, reps * period, loop_node)
        if best is not None:
            _, span, loop_node = best
            body.append(loop_node)
            renames.update(loop_node.exit_renames)
            for c in loop_node.calls:
                defined.update(c.output_names)
            cursor += span
        else:
            call = calls[cursor]
            if renames:
                call = replace(call, input_names=apply_renames(call.input_names))
            body.append(call)
            defined.update(call.output_names)
            cursor += 1
    return body, renames
