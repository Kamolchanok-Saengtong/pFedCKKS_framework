"""CKKS helpers (TenSEAL): context creation and (de)serialisation of model parameters."""
from __future__ import annotations

import numpy as np
import tenseal as ts
import torch

from .config import Config


def make_context(cfg: Config) -> ts.Context:
    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=cfg.poly,
        coeff_mod_bit_sizes=cfg.coeff_mod_bit_sizes,
    )
    context.generate_galois_keys()
    context.global_scale = cfg.global_scale
    return context


def encrypt_params(params, context, poly_modulus_degree):
    """Flatten ``params`` and encrypt them in CKKS vectors of size poly/2. Returns a list of bytes."""
    chunk_size = poly_modulus_degree // 2
    all_params = np.concatenate([p.flatten() for p in params])
    chunks = torch.split(torch.from_numpy(all_params), chunk_size)
    return [ts.ckks_vector(context, chunk.tolist()).serialize() for chunk in chunks]


def decrypt_params(flat_enc_list, context, model, float_16: bool, backbone_only: bool = False):
    """Decrypt chunks and rebuild one numpy array per state-dict entry of ``model``.

    ``backbone_only`` (FedPer) restricts this to the ``backbone.*`` entries; the
    personalised head never leaves the client.
    """
    if backbone_only:
        keys = [k for k in model.state_dict().keys() if k.startswith("backbone.")]
        total_params = sum(np.prod(model.state_dict()[k].shape) for k in keys)
    else:
        keys = list(model.state_dict().keys())
        total_params = sum(np.prod(p.shape) for p in model.parameters())

    flat_decrypted = []
    for serialized_vec in flat_enc_list:
        flat_decrypted.extend(ts.ckks_vector_from(context, serialized_vec).decrypt())
    assert len(flat_decrypted) >= total_params, (
        f"Decrypted total: {len(flat_decrypted)}, expected: {total_params}"
    )

    dtype = np.float16 if float_16 else np.float32
    out, offset = [], 0
    for key in keys:
        shape = model.state_dict()[key].shape
        size = np.prod(shape)
        out.append(np.array(flat_decrypted[offset: offset + size], dtype=dtype).reshape(shape))
        offset += size
    return out
