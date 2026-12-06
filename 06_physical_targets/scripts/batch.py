import torch


def move_batch(batch, device: torch.device):
    for store_name in ("x", "pos", "batch", "edge_index", "edge_vec"):
        store = getattr(batch, store_name)
        for key, value in store.items():
            store[key] = value.to(device, non_blocking=True)
    batch.atomic_numbers = batch.atomic_numbers.to(device, non_blocking=True)
    batch.atom_graph_index = batch.atom_graph_index.to(device, non_blocking=True)
    batch.lattice = batch.lattice.to(device, non_blocking=True)
    if batch.energy_eV is not None:
        batch.energy_eV = batch.energy_eV.to(device, non_blocking=True)
    if batch.energy_mask is not None:
        batch.energy_mask = batch.energy_mask.to(device, non_blocking=True)
    if batch.target_transmission is not None:
        batch.target_transmission = batch.target_transmission.to(
            device, non_blocking=True
        )
    if batch.target_mask is not None:
        batch.target_mask = batch.target_mask.to(device, non_blocking=True)
    return batch
