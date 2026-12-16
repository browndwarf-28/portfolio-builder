# Portfolio Builder | HRP versus Mean-Variance

Explore HRP, NCO, long-only minimum variance and equal weighting using historical monthly ETF snapshots through December 2025. Choose at least three ETFs and raw or RMT covariance. The app retains the precomputed cluster assignments and prunes the original tree for the selection. The 2008 and 2020 scenarios replay the selected weights as buy-and-hold positions without fees. Approval is simulated and places no orders.

## Streamlit Community Cloud

Use Python 3.12 and main file `streamlit_app.py` at the repository root. Keep app/, tests/ and models/ intact. The gzip snapshot is read directly. No secrets, market data downloads or custom PYTHONPATH are needed. This is the app-only repository. Publishing it also exposes the historical inputs in the snapshot.

## Run locally with Python 3.12

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m streamlit run streamlit_app.py
```

## Example

Select 2025-12-31, SPY, SHY and GLD, RMT and a 30% drawdown limit. Evaluate and approve the eligible 1/N portfolio. The other allocations exceed the 40% single-ETF cap.
