# Jupyter graph display fix

The notebook now runs `%matplotlib inline` **before** any Matplotlib or Seaborn import. This tells Jupyter to embed plots beneath their code cells instead of relying on the non-interactive `FigureCanvasAgg` display backend.

## Running locally

1. Open `Coding_process.ipynb` from the `Parkinsons_ML_Final` folder.
2. Choose **Kernel > Restart Kernel and Run All Cells** (or **Restart & Run All**). The new plotting setup cell must run first.
3. You should see histograms, box plots, a heatmap, pair plots, and a feature importance chart.

If you previously set `MPLBACKEND=Agg` globally, remove that override or restart Jupyter from a clean shell.

Note that charts are for *exploratory research*, not clinically validated diagnostics.
