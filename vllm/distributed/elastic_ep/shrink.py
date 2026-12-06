# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Sequence


def scale_down_rank_mapping(
    old_size: int,
    new_size: int,
    removed_dp_ranks: Sequence[int] | None = None,
    *,
    ep_ranks_per_dp_rank: int = 1,
) -> dict[int, int]:
    """Map old ranks to dense target ranks, using -1 for departing ranks."""
    if not 0 < new_size < old_size or ep_ranks_per_dp_rank < 1:
        raise ValueError("invalid scale-down topology")
    if removed_dp_ranks is None:
        removed_dp_ranks = range(new_size, old_size)
    removed = set(removed_dp_ranks)
    if (
        len(removed) != len(removed_dp_ranks)
        or len(removed) != old_size - new_size
        or any(type(rank) is not int or not 0 <= rank < old_size for rank in removed)
    ):
        raise ValueError(
            "removed_dp_ranks must identify exactly the departing DP ranks"
        )
    mapping: dict[int, int] = {}
    next_rank = 0
    for old_rank in range(old_size * ep_ranks_per_dp_rank):
        if old_rank // ep_ranks_per_dp_rank in removed:
            mapping[old_rank] = -1
        else:
            mapping[old_rank] = next_rank
            next_rank += 1
    return mapping
