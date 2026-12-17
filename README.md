# Spatial Statistics for Positional Voting Rules

Each folder is one experiment: `run.py` computes the results and writes them to `data/`, and `plot.py` draws the paper's figures from `data/` into `figures/`. All the shared code is in `common/`.

```bash
pip install -r requirements.txt
cd seats_votes && python run.py && python plot.py
```

| Folder | In the paper |
|---|---|
| `voronoi_cells` | Figure 1 (Section 1; no data) |
| `factions` | Figure 2 (Sections 1 and 5.2) |
| `borda_surfaces` | Figure 3 (Section 3.4) |
| `score_profiles` | Figure 4 (Section 5.1); `limits.py` computes each rule's limit as m grows (the gray bands of Figure 4) |
| `winner_density` | Figure 5 (Section 5.2) |
| `calibration` | Figure 6 (Section 5.1 and Appendix B.8) |
| `borda_centrism` | Figure 7 (Section 5.3) and Table 3 (Appendix B.4) |
| `dimensions` | Figure 8 (Section 5.4) |
| `seats_votes` | Figure 9 (Section 5.5) |
| `ballot_depth` | Figure 10 (Section 5.5); `symmetry_check.py` gives the one-sidedness check quoted in Section 5.5 (no figure) |
| `reflection_diagram` | Figure 11 (Appendix A.2; no data) |
| `borda_moments` | Figures 12 and 13 (Appendix B.2) |
| `borda_winner` | Figure 14 (Appendix B.5) |
| `plurality_boundary` | Figures 15 and 16 (Appendices B.6 and B.7) |
| `representativeness` | Figures 17 and 18 (Appendix B.9) |
| `borda_checks` | Numerical checks in Appendices B.3 and A.4 (no figure) |

`common/elections.py` samples voters and candidates and runs the rules, `common/distributions.py` holds the other voter and candidate distributions, and `common/limits.py` integrates the limits of Theorem 4.3, Proposition 4.6 and the expected Borda score numerically. `common/plotting.py` gives every rule its class color: red for relatively proportional rules, purple for moderate-focused ones and brown for concave ones such as Borda.

All random seeds are fixed.
