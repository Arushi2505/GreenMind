# GreenMind

GreenMind is a collaborative agriculture technology project organized into two independent workspaces.

## Repository Structure

```text
.
|-- Crop Recommendation/      # Crop recommendation ML app and analysis workflow
`-- Greenhouse Management/    # Co-author workspace for greenhouse management files
```

## Workspaces

### Crop Recommendation

This folder contains the crop recommendation machine learning project, including the Flask app, dataset, training notebook, explainability script, analysis outputs, and project-specific README.

Start here:

```text
Crop Recommendation/README.md
```

Recommended workflow:

1. Run `crop-recommendation.ipynb`
2. Run `python crop_explainability.py`
3. Run `python app.py`

### Greenhouse Management

This folder is reserved for the greenhouse management part of the project. It currently contains only a `.gitkeep` placeholder so the folder appears on GitHub.

## Notes

- Model artifacts in `saved_models/` are intentionally ignored because they are generated files and may not be portable across Python or library versions.
- Local virtual environments such as `myenv/`, `.venv/`, and `venv/` are not tracked.
- Co-author access can be added later from the GitHub repository settings.
