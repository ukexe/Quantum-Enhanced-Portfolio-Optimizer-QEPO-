# Q1 Repository Repair and Cleanup Report

Date: 2026-07-14

## Initial State

- Branch: `main`
- HEAD: `db45f857ddd790d3d58852f1e5b549f1b6a84161`
- Tracked deletions: 95
- Modified tracked files: 0
- Untracked files: 0
- Merge conflicts: 0

## Deletion Classification

Every deleted path was classified.

| Classification | Count | Decision |
|---|---:|---|
| Frontend package lock | 1 | Restored |
| Local multi-agent/IDE tooling | 68 | Intentional deletion |
| Task Master scaffolding | 21 | Intentional deletion |
| Generated backtest CSV output | 4 | Intentional deletion |
| Invalid historical gitlink (`my-app`) | 1 | Intentional deletion |
| Unclassified application source | 0 | None |

The complete path-by-path classification is stored at:

`E:\source-protection\20260714-094000\reports\phase8-q1-deletion-classification.json`

## Restored File

`quantum-portfolio-web/package-lock.json`

Reason:

- It is required for reproducible frontend installation.
- Its deletion was inconsistent with retaining `package.json`.
- It is application build metadata, not local tool state.

## Intentional Deletions

### Local Tooling

Removed paths cover Cursor, Cline, Gemini, Kilo, Kiro, Roo, Trae, Windsurf, Zed, MCP, and generic agent instruction files. These duplicate tool-specific guidance and may contain machine-local configuration.

They remain recoverable through Git history and the verified Phase 1 bundle.

### Task Master

The deleted `.taskmaster` tree contains planning scaffolding, generated task files, templates, reports, and local tool configuration. The project source, README, package metadata, and tests remain.

The entire historical Task Master tree remains available in Git history and the external bundle.

### Backtest CSVs

The four deleted CSV files are generated result artifacts:

- `backtest_perf.csv`
- `equity_curve.csv`
- `exposures.csv`
- `portfolio_alloc.csv`

They are now ignored under `quantum-portfolio/data/backtest/*.csv`.

### `my-app`

The tracked `my-app` entry is an invalid/unavailable gitlink without usable `.gitmodules` metadata. The active application is `quantum-portfolio-web`, so the broken link remains deleted.

## Ignore Rules Added

- Tool-specific local state directories
- MCP and agent instruction files
- Entire `.taskmaster` tree
- Generated backtest CSVs
- Broken historical `my-app` path

## Known Application Issues Not Fixed by Cleanup

- The data CLI does not create `covariance.parquet`, which optimize/backtest commands require.
- Post-processing is invoked with an incompatible argument/return contract.
- Backtest wrappers index dictionary results as tuples.
- Optimizer errors silently fall back to equal weights.
- Configuration keys differ between YAML files and runtime code.
- `qiskit-optimization` and a Parquet engine are missing from manifests.
- The public Sharpe implementation is a placeholder.
- The QUBO formulation contains competing cardinality targets.
- The web backend simulates jobs and hardcodes results rather than invoking the core library.
- The “PDF” report path returns HTML.

## Recommended Future Work

1. Create a single tested CLI pipeline from ingestion through covariance, optimization, and reporting.
2. Align function contracts and configuration schemas.
3. Add missing runtime dependencies.
4. Remove silent equal-weight fallback in favor of explicit failures.
5. Connect the web backend to the actual `qepo` package.
6. Replace simulated results with measured outputs.
7. Add frontend tests and end-to-end tests.
