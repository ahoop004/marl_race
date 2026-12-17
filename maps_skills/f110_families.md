# F110 circuit families

Open browse.html locally and choose a square in the matrix. It contains the previews for all 66 families and works offline. The diagonal selects one reference. The other squares select pairs, so reversing the order shows the same three maps. For the complete inventory see coverage.csv. The level order uses the mean difficulty score, which is provisional until calibrated against driving runs. The levels are relative to each family.

## Contents

* 33 single-reference circuits cover the 11 original bundles under marl_race/maps. The separate maps_generated corpus contains generated practice tracks and is outside this reference set.
* 165 blends cover all 55 unordered pairs. Each original therefore contributes to 33 generated tracks across the entire collection.
* curriculum.csv records the individual paths relative to f110_families, actual scores and geometry, and the numerical design targets where applicable. references.json identifies each source by its relative path and geometry checksum.
* Each bundle includes a YAML file, occupancy rasters, walls, centerline, ten named starting positions, geometry reports, difficulty JSON and CSV, an annotated PNG and a provenance file ending in _sectors.json. Use track_inverted=false. Select the folder above the three maps for single-family discovery.
* validation.json covers simulator loading, centerline closure, gate direction, spawn handling, lidar and collision checks. It does not establish full-lap policy performance. See driving-demand.md and rounds_2.md for score and annotation definitions.

## How the circuits were generated

All new centerlines are procedural. For city and race circuits, the generator reads current measurements from the original bundles. It samples turn angles and radii by category, preserves paired lobes in chicanes and S-curves, shuffles the resulting blocks and solves for straight lengths to close each lap. It rejects self-intersections and selects three candidates using measured straight share, absolute heading change, maneuver counts, RMS curvature and score separation. The eight race circuits contribute equally when paired. Fractional target counts are rounded probabilistically. Measurements are approximate, and single counts and scores may vary between candidates.

The three simpler references need different handling. The compact L contributes tight bends and a narrow corridor. Its standalone variants are enlarged for the starting grid. The circle contributes long sustained arcs. Its standalone variants use ovals. The open line2 contributes a straight of approximately 99 m. A return path makes each variant a closed circuit. The width of line2 is unavailable in the source wall measurements, so the standalone template uses a nominal 2.4 m. Blends with these three prioritize their distinguishing features. When both sources are simple, the corresponding templates are combined directly and the numerical target columns are left empty.

## Reproducing the collection

Use the development requirements in map-edit and the adjacent marl_race checkout. Run these commands from the project root.

```sh
python3 scripts/generate_f110_families.py
python3 scripts/audit_f110_families.py
python3 scripts/f110_family_browser.py generated_maps/f110_families
```
