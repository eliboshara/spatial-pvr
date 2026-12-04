# Spatial Statistics for Positional Voting Rules

Code and data for the paper. Each folder is one experiment: `run.py` computes the results and writes them to `data/`, and `plot.py` draws the paper's figures from `data/` into `figures/`. Shared code is in `common/`.

```bash
pip install -r requirements.txt    # Python 3.11 to 3.13
cd seats_votes && python run.py && python plot.py
```

| Folder | In the paper |
|---|---|
| `voronoi_cells` | Figure 1 (Section 1; no data) |
| `borda_surfaces` | Figures 2 and 3 (Section 3.4) |
| `score_profiles` | Figure 4 (Section 5.1) |
| `calibration` | Figure 5 (Section 5.1 and Appendix C.4) |
| `borda_centrism` | Figure 6 (Section 5.2) and Table 2 (Appendix C.5) |
| `winner_density` | Figure 7 (Section 5.3) |
| `factions` | Figure 8 (Section 5.3) |
| `dimensions` | Figure 9 (Section 5.4) |
| `seats_votes` | Figure 10 (Section 5.5) |
| `ballot_depth` | Figure 11 (Section 5.5) |
| `cultures` | Figures 12 and 13 (Section 5.6 and Appendix C.6) |
| `plurality_boundary` | Figure 14 (Appendix A.4) and Figure 19 (Appendix C.2) |
| `borda_moments` | Figures 15 and 16 (Appendix A.5) |
| `reflection_diagram` | Figure 17 (Appendix B.1; no data) |
| `borda_winner` | Figure 18 (Appendix C.1) |
| `representativeness` | Figures 20 and 21 (Appendix C.3) |
| `borda_checks` | Numerical checks in Appendices A.3 and B.3 (no figure) |

`common/elections.py` samples voters and candidates and runs the rules, `common/distributions.py` holds the other voter and candidate distributions, `common/unfolding.py` fits maps to ranked ballots (Section 5.6 and Appendix C.6), and `common/plotting.py` sets the figure style. Figures are drawn at the width at which the paper prints them, with TrueType fonts.

The statistical cultures of `cultures` are sampled with [prefsampling](https://github.com/COMSOC-Community/prefsampling). The Scottish council elections come from [scot-elex](https://github.com/mggg/scot-elex), which `cultures/run.py` clones into `cultures/data/scot-elex` on its first run (the ballots are not redistributed here), and are loaded with [VoteKit](https://github.com/mggg/VoteKit). `cultures/check_votekit.py` checks that the committees of `cultures/run.py` agree with VoteKit's own SNTV, block plurality and Borda elections on these ballots.

All random seeds are fixed, and results do not depend on the number of cores. On ten cores, `borda_centrism` and `cultures` take about half an hour each; the other experiments take minutes.
