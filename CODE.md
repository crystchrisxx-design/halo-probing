# Halo probing — reference implementation

This directory ships the code accompanying the preprint
*Halo Probing: A Local-Scale Sampling Operator for Adaptive Particle Discretizations*.

## Files

| File | Content |
|---|---|
| `halo_core.py` | measurement operator, legality gate, compensation, spawning, transfer |
| `halo_algo_min.py` | the transition-band algorithm (single file, 1-D demonstration) |
| `check_all.py` | self-contained verification suite (13 checks) |

## Requirements

```
python3 >= 3.9
numpy
```

## Run

```bash
python3 check_all.py      # 13 checks; exit status 0 on success
python3 halo_algo_min.py  # 1-D demonstration: a pressure pulse crossing a seam
```

## Scope and limitations

* The implementation is one-dimensional. The operators are dimension-independent
  in form, but only the 1-D version has been verified.
* The transition algorithm has been validated on: a uniform state (exactly static),
  an acoustic pulse crossing the seam (0.76% mean density deviation against an
  all-particle reference), and mass conservation to machine precision.
* The host solver (continuity equation with a delta-SPH term) is provided only for
  the demonstration; it is not a production flow solver.
* Boundaries at the far ends of the domain are treated by reflection; they are
  outside the scope of the transition operator.

## Licence

MIT (code). The preprint text is licensed CC-BY-4.0.
