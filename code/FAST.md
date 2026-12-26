# Fast version of the combined model

Same model, same numbers, about 5 times faster per bat update. CPU only, no new packages, no existing file changed.

| File | What it does |
|---|---|
| `library/FastSwarm.py` | the faster functions; the traps are listed at the top |
| `SCRIPT_Final.py` | runs the combined model with them, into `results/final/` |
| `SCRIPT_Fast_Check.py` | compares fast and original exactly |
| `fast_reference.json` | short runs from the development laptop, to compare another machine with |

## On a new machine (in WSL2, from `code/`)

Use the same Python and package versions as the laptop (`requirements.txt`, `SETUP.md`): Python 3.11, numpy 1.26.4,
scipy 1.14.1, pandas 2.2.2. Keep the project in the Linux file system (`~/...`), not under `/mnt/c`, and the laptop
plugged in with battery saver off.

Git does not carry `results/`, so copy these two files from the laptop into `code/results/`:
`combined_calibration.json` and `cohesion_calibration.json` (the zone edges). For the optional check below also
`results/vertical/vertical_branched_v1_fc1_000.pck` (1 GB).

```bash
python SCRIPT_Fast_Check.py              # 1. fast = original on this machine? must say "7 of 7 identical"
python SCRIPT_Fast_Check.py --machine    # 2. same digits as the development laptop? (may differ, see below)
python SCRIPT_Final.py --speed-test      # 3. best number of workers and a time estimate
```

Optional: `python SCRIPT_Fast_Check.py --saved branched 0` repeats a complete saved run and compares its whole log.

If step 2 reports differences, that is not an error: another processor or library version can change the last digits.
It only means that all runs compared with each other must come from one machine.

## Arenas can change

The scripts look arenas up by name (`python SCRIPT_Final.py --list-arenas`): everything in `library/ExtraArenas.py` and
every `arenas/<name>.svg`. New ones work without changing any script here. The file name of a run contains a fingerprint
of the arena's geometry, so after an arena is changed its runs are made again under a new name, and old and new are never mixed.
After changing arenas, delete `fast_reference.json` and record it again with `python SCRIPT_Fast_Check.py --record`.

## Result runs (only when the arenas and zone edges are final)

```bash
python SCRIPT_Final.py --arenas sloped_curved --dry-run
python SCRIPT_Final.py --arenas sloped_curved --workers 6      # number from the speed test
python SCRIPT_Final.py --summarize
```

15 replications, 25 bats, at most 300 steps. Rerun the same command to resume; only runs in progress are lost.
`--backend original` uses the unchanged functions. Pulse tables (`all_pulse_data`) are not stored, logs are complete.
