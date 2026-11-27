# COMP6704-PD

Code for the COMP6704 individual assignment *Constrained Optimization for LLM Length Control*.

## Run

```bash
uv sync
git clone https://github.com/lupantech/PromptPG
uv run python scripts/prepare_tabmwp.py --promptpg-dir PromptPG/data/tabmwp
SFT_MODEL=<SFT checkpoint> bash scripts/run_experiment.sh s4b-dr-T32
```

## License

Apache-2.0, inherited from LEASH.
