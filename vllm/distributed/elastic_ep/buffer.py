# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import torch


def ep_slots(dp_slots: tuple[int, ...], ep_size: int) -> tuple[int, ...]:
    if not dp_slots:
        return tuple(range(ep_size))
    lanes, remainder = divmod(ep_size, len(dp_slots))
    assert lanes and not remainder
    return tuple(slot * lanes + lane for slot in dp_slots for lane in range(lanes))


class ElasticEPBuffer:
    """Membership and expert addresses of a persistent EP transport buffer."""

    def __init__(
        self,
        buffer: Any,
        slots: tuple[int, ...],
        capacity: int,
        local_experts: int,
        external_eep: bool,
        index_dtype: torch.dtype,
    ):
        self.buffer = buffer
        self.max_num_ep_ranks = capacity
        self.local_experts = local_experts
        self.connected = set(slots)
        self.active = slots
        self.expert_slots = (
            torch.empty(capacity * local_experts, device="cuda", dtype=index_dtype)
            if external_eep
            else None
        )
        self._update_expert_slots(slots)
        buffer.connect_ranks(list(slots))

    @property
    def active_ep_size(self) -> int:
        return max(self.active) + 1

    def expected_mask(self) -> torch.Tensor:
        active = set(self.active)
        return torch.tensor(
            [int(slot not in active) for slot in range(self.active_ep_size)],
            device="cuda",
            dtype=torch.int32,
        )

    def _update_expert_slots(self, slots: tuple[int, ...]) -> None:
        if self.expert_slots is None:
            return
        addresses = [
            slot * self.local_experts + i
            for slot in slots
            for i in range(self.local_experts)
        ]
        self.expert_slots[: len(addresses)].copy_(
            torch.tensor(addresses, dtype=self.expert_slots.dtype)
        )

    def stage(self, slots: tuple[int, ...], store) -> None:
        joining = sorted(set(slots) - self.connected)
        if joining:
            self.buffer.set_tcp_store_group(store)
            self.buffer.connect_ranks(joining, activate=False)
            self.connected.update(joining)

    def commit(self, slots: tuple[int, ...], store) -> None:
        self.stage(slots, store)
        self.buffer.set_tcp_store_group(store)
        retiring = sorted(self.connected.difference(slots))
        if retiring:
            self.buffer.disconnect_ranks(retiring)
            self.connected.difference_update(retiring)
        for slot in sorted(set(slots).difference(self.active)):
            self.buffer.update_mask_buffer(slot, mask=False)
        self._update_expert_slots(slots)
        torch.accelerator.synchronize()
        self.active = slots
