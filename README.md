# Spatial Statistics for Positional Voting Rules

Each folder is one experiment: `run.py` computes the results and writes them to `data/`, and `plot.py` draws the paper's figures from `data/` into `figures/`. All the shared code is in `common/`.

```bash
pip install -r requirements.txt
cd seats_votes && python run.py && python plot.py
```

| Folder | In the paper |
|---|---|
| `voronoi_cells` | Figure 1 (Section 1; no data) |
| `factions` | Figure 2 (Sections 1 and 5.3) |
| `borda_surfaces` | Figure 3 (Section 3.4) |
| `score_profiles` | Figure 4 (Section 5.1) |
| `calibration` | Figure 5 (Section 5.1 and Appendix B.8) |
| `borda_centrism` | Figure 6 (Section 5.2) and Table 3 (Appendix B.4) |
| `winner_density` | Figure 7 (Section 5.3) |
| `dimensions` | Figure 8 (Section 5.4) |
| `seats_votes` | Figure 9 (Section 5.5) |
| `ballot_depth` | Figure 10 (Section 5.5 and Appendix B.10) |
| `cultures` | Figures 11 and 12 (Section 5.6 and Appendix B.11); `line_fit.py` fits the single-peaked elections on a line (Section 5.6) |
| `reflection_diagram` | Figure 13 (Appendix A.2; no data) |
| `borda_moments` | Figures 14 and 15 (Appendix B.2) |
| `borda_winner` | Figure 16 (Appendix B.5) |
| `plurality_boundary` | Figures 17 and 18 (Appendices B.6 and B.7) |
| `representativeness` | Figures 19 and 20 (Appendix B.9) |
| `borda_checks` | Numerical checks in Appendices B.3 and A.4 (no figure) |

`common/elections.py` samples voters and candidates and runs the rules, `common/distributions.py` holds the other voter and candidate distributions, and `common/unfolding.py` fits maps to ranked ballots (Section 5.6 and Appendix B.11).

The statistical cultures of `cultures` are sampled with [prefsampling](https://github.com/COMSOC-Community/prefsampling). The Scottish council elections come from [scot-elex](https://github.com/mggg/scot-elex), which `cultures/run.py` clones into `cultures/data/scot-elex` on its first run (the ballots are not redistributed here), and are loaded with [VoteKit](https://github.com/mggg/VoteKit). `cultures/check_votekit.py` checks that the committees of `cultures/run.py` agree with VoteKit's own SNTV, block plurality and Borda elections on these ballots.

All random seeds are fixed.
