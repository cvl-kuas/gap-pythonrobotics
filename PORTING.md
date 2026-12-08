# Porting conventions

How a PythonRobotics algorithm becomes a GaP bundle in this registry. The
GaP side of the contract (SKILL.md frontmatter, `@tool`, `gap skills check`)
is documented in [graph-as-policy](https://github.com/graph-robots/graph-as-policy)'s `docs/skills.md`; this file only records
the choices specific to this port. `tools/grid-planning/` is the reference
bundle.

## Layout

```
tools/<bundle>/
├── SKILL.md      # frontmatter + body (When to use / When NOT to use / Gotchas)
├── tools.py      # thin typed @tool wrappers only
└── _<topic>.py   # the ported algorithm (underscore = private, not discovered)
tests/test_<bundle with - → _>.py
```

One bundle per PythonRobotics topic, named after the capability. Tools are
`<bundle>.<snake_case_algorithm>`. Each bundle has an extra of the same name
in `pyproject.toml` (`[]` when numpy/scipy suffice).

## What changes relative to upstream

- **No plotting, no printing, no `main()`.** matplotlib is never imported.
- **Stateless.** A tool is a function of its arguments. Filters and
  controllers take the previous state in and hand the new state back; no
  module-level state, no classes held between calls.
- **Deterministic.** Anything random takes `seed: int | None = None` and
  draws from `numpy.random.default_rng(seed)`; never the global RNG.
- **Clean exits.** "No path", "did not converge" and similar outcomes are
  results, not exceptions: return `found`/`converged: False` and a `reason`
  string (`"ok"` on success). Malformed arguments raise `ValueError`.
- **Same maths.** Keep upstream's algorithm and default parameters so results
  are comparable; data-structure speed-ups (heaps, KD-trees, vectorising) are
  fine. Record deliberate deviations in the module docstring and in
  `## Gotchas`.
- **Upstream bugs.** When upstream's formula is wrong, the correct one is
  the default and upstream's stays selectable by an argument (for example
  `slam.ekf_slam_step(covariance_prediction="upstream")`), so the port can
  still be compared with upstream number for number. Test both: the
  upstream mode against upstream, the default against ground truth.

## Data conventions

- SI units, radians, right-handed, planar unless stated.
- Point: `[x, y]`. Point list: `[[x, y], ...]` (not separate `ox`/`oy`
  lists). Pose: `[x, y, yaw]`. Circle obstacle: `[x, y, radius]`.
  Bounds: `[min_x, min_y, max_x, max_y]`.
- Inputs are annotated `list[float]`, `list[list[float]]`, scalars — and are
  read through `numpy.asarray`, so arrays work too. Outputs are a `TypedDict`
  of plain Python `float`/`int`/`bool`/`str`/lists (JSON-serialisable; they
  end up in graph traces). Comment each TypedDict field.
- Every parameter has a type annotation and, where sensible, upstream's
  default. The docstring's `Args:` section gives units.

## Attribution

Every `_<topic>.py` starts with a docstring naming the upstream file(s) it
was ported from and the line
`Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).`
See `LICENSE`.

## Tests

CPU-only, fast (the whole suite runs in seconds), driven through the
`tool_registry` fixture (`tool_registry.invoke(name, None, **kwargs)`):

1. every tool is registered with a typed schema;
2. a happy path with a geometric/physical assertion, not just "returns";
3. at least one clean failure exit and one `ValueError`;
4. at least one **numerical comparison with upstream**: run the original
   PythonRobotics code on its own demo scenario, record the number in the
   test as a constant, and assert the port reproduces it. Never write a
   reference constant that was not actually measured.

## Before committing

```bash
gap skills check --skills .     # every bundle PASS, no WARN
pytest tests -q
ruff check .
gap check --skills .            # bundle READY
```
