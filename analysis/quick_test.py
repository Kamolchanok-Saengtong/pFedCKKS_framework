# import tenseal as ts
# import time
# import numpy as np

# poly_modulus_degree = 8192
# chunk_size = poly_modulus_degree // 2
# dummy = np.random.randn(chunk_size).tolist()

# for outer in [32, 36, 40]:
#     for inner in [26]:
#         bits = [outer, inner, outer]
#         ctx = ts.context(ts.SCHEME_TYPE.CKKS,
#                          poly_modulus_degree=poly_modulus_degree,
#                          coeff_mod_bit_sizes=bits)
#         ctx.global_scale = 2**inner

#         enc_times = []
#         ser_times = []
#         deser_times = []
#         dec_times = []

#         for _ in range(100):
#             # encrypt
#             t0 = time.perf_counter()
#             enc = ts.ckks_vector(ctx, dummy)
#             t1 = time.perf_counter()

#             # serialize
#             blob = enc.serialize()
#             t2 = time.perf_counter()

#             # deserialize
#             enc2 = ts.ckks_vector_from(ctx, blob)
#             t3 = time.perf_counter()

#             # decrypt
#             dec = enc2.decrypt()
#             t4 = time.perf_counter()

#             enc_times.append(t1 - t0)
#             ser_times.append(t2 - t1)
#             deser_times.append(t3 - t2)
#             dec_times.append(t4 - t3)

#         print("outer=%d | encrypt=%.2fms | serialize=%.2fms | deserialize=%.2fms | decrypt=%.2fms | total=%.2fms" % (
#             outer,
#             np.mean(enc_times)*1000,
#             np.mean(ser_times)*1000,
#             np.mean(deser_times)*1000,
#             np.mean(dec_times)*1000,
#             (np.mean(enc_times)+np.mean(ser_times)+np.mean(deser_times)+np.mean(dec_times))*1000
#         ))
import tenseal as ts
import time
import numpy as np
import torch
import torch.nn as nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5, padding=2)
        self.pool  = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, padding=2)
        self.fc1   = nn.Linear(7 * 7 * 64, 2048)
        self.fc2   = nn.Linear(2048, 62)

    def forward(self, x):
        pass


model      = Net()
params     = [p.detach().cpu().numpy() for p in model.parameters()]
all_params = np.concatenate([p.flatten() for p in params])

poly       = 8192
chunk_size = poly // 2
chunks     = torch.split(torch.from_numpy(all_params), chunk_size)

print("Total params: %d, Chunks: %d\n" % (len(all_params), len(chunks)))

INNER = 26  # fixed inner prime

# Outer primes: 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40
outer_values = list(range(20, 42, 2))

print(f"{'outer':>6} | {'enc+ser':>10} | {'deser+dec':>10} | {'total':>10} | {'±':>8} | {'size':>8}")
print("-" * 65)

for outer in outer_values:
    bits = [outer, INNER, outer]

    # CKKS requires: sum(coeff_mod_bit_sizes) <= max bits for poly degree
    # poly=8192 → max ~218 bits total; skip if over limit
    total_bits = sum(bits)
    if total_bits > 218:
        print(f"{outer:>6} | SKIPPED (total coeff bits {total_bits} > 218 for poly=8192)")
        continue

    ctx = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=poly,
        coeff_mod_bit_sizes=bits,
    )
    ctx.global_scale = 2 ** INNER

    runs = []
    for _ in range(10):
        t0 = time.perf_counter()
        # encrypt + serialize (client side)
        ser_list = []
        for chunk in chunks:
            enc = ts.ckks_vector(ctx, chunk.tolist())
            ser_list.append(enc.serialize())
        t1 = time.perf_counter()
        # deserialize + decrypt (client side on receive)
        for s in ser_list:
            v = ts.ckks_vector_from(ctx, s)
            v.decrypt()
        t2 = time.perf_counter()
        runs.append((t1 - t0, t2 - t1, t2 - t0))

    enc_avg = np.mean([r[0] for r in runs]) * 1000
    dec_avg = np.mean([r[1] for r in runs]) * 1000
    tot_avg = np.mean([r[2] for r in runs]) * 1000
    tot_std = np.std( [r[2] for r in runs]) * 1000
    size_mb = sum(len(s) for s in ser_list) / (1024 * 1024)

    print(f"{outer:>6} | {enc_avg:>9.1f}ms | {dec_avg:>9.1f}ms | "
          f"{tot_avg:>9.1f}ms | {tot_std:>7.1f}ms | {size_mb:>6.2f}MB")