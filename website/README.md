# Website: utility-directed conformal prediction reproduction

A static Vite and TypeScript site. It shows the Table 4 replay, the cost-spread sweep (AMENDMENT-1: 4 cost spreads by 11 table-error levels), the sealed {1, 2, 3} cost-error study and an inspector for its 600 paired units.

- `npm ci` installs the build tools (Vite, TypeScript) and the two self-hosted font packages.
- `npm run build` runs `build/project_data.py`, which writes `public/data.json` from the sealed run and the sweep's summary only after every validation in `results/` passed and its inputs still match their hashes, then builds `dist/`.
- `npm run check` runs `build/check_projection.py`, which compares every value in the built `dist/data.json` with the unit files, both summaries and claims.json.
- `python3 website/tools/check_export.py <record.json>` (from the package folder) checks a unit record downloaded from the inspector.
- `npm run preview` serves `dist/` on 127.0.0.1.

The page carries `noindex` until it is published. Design decisions are in `UI-SPEC.md`; the design reviews are in `TASTE_REVIEW.md` and `UNSLOP_REVIEW.md`.
