# ej_lowv_cone

Dust launched from Dimorphos at the DART impact (2022-09-26 23:14:24 UTC), followed under the gravity of Didymos, Dimorphos and the Sun, the J2 of both bodies, and solar radiation pressure with the shadows of both bodies. The dust has no mass.

## Run

    make
    ./rebound -n 24 -qpr 1.0 -f dust.txt

- `-n` OpenMP threads
- `-qpr` radiation pressure efficiency
- `-intg` 1 IAS15 (default), 2 Bulirsch-Stoer
- `-f` input: one particle per line, `ID x y z vx vy vz radius density`, cgs, relative to Dimorphos

Output at the times in `output_days`:

- `particles.txt` (binary): for each output, `N` (int) and `t` (double), then `hash x y z vx vy vz r` (doubles) for the four bodies and the dust left; SI, centred on the Didymos-Dimorphos barycentre
- `collide.txt` (binary): `flag` (int; 1 Didymos, 2 Dimorphos), `hash` (int), `t` (double) for each particle that hit a body
- `deleted_particles.csv`: input particles skipped at the start

## How it runs

The dust has no mass, so the bodies do not depend on it. Didymos, Dimorphos, the Sun and the Earth are integrated once and stored every 600 s, with quintic Hermite interpolation in between. Each dust particle is then integrated on its own with IAS15, the particles in parallel.

A particle on its own would take much longer steps than in a shared integration, so its step is capped at 600 s within 20 km of the barycentre, growing as (d/20 km)^1.5 further out. The step may not fall below 1e-6 s: at the edge of a shadow the radiation force jumps, and IAS15 would otherwise keep halving the step there.

Collisions are checked every 60 s, when the frame is also moved back to the barycentre. `dt_history.csv`, `archive.bin` and `a_e_t*.csv` are no longer written.

## Speed

To 1,520 days on one thread a particle takes 10-11 ms, against 118 ms with 1,000 particles in one shared integration. 136,462 particles take 63 s on 24 threads. The positions differ from the shared integration by less than the shared integration itself changes when the particles are grouped differently.
