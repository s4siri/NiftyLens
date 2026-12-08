# Hand-labelled headlines

`infinews_sample.csv` holds 300 headlines picked by `uv run python -m niftylens.sentiment.sampling`
(settings in `configs/labelling.toml`). Each of us labels a copy independently, following
`docs/labelling_guide.md`, and saves it as `infinews_<name>.csv`.

Columns: `id, headline, company, label, notes, date, url`. `company` is the NSE symbol the
headline is labelled for; `label` is `positive`, `negative` or `neutral`.

## Source and licence

The headlines are taken unchanged from the IN-FINews dataset:

> Sayan Chakraborty (with Debaditya Barman and Abu Sufian), *Indian Stock Market News Dataset
> (IN-FINews)*, Zenodo, 2025. https://doi.org/10.5281/zenodo.16991843

IN-FINews is published under the Creative Commons Attribution 4.0 licence (CC BY 4.0). The
labels are our own work.
