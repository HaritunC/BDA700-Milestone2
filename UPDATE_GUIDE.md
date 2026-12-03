# Apply the visual and SHAP update

1. Extract this ZIP into a temporary folder so you can review its contents.
2. Copy ALL extracted files and folders directly into your existing **Milestone 2** folder.
   Replace matching files. Keep data/, results/, and .streamlit/ as subfolders.
   Do not place these files in another nested Cleveland project folder.
   Leave your existing .venv311 and .git folders alone.
3. In your activated (.venv311) PowerShell terminal, run:

```powershell
python -m pip install -r requirements-dev.txt
python -m streamlit run classification_app.py
```

SHAP is newly required. The included saved model and explanations are ready to use;
you do not need to rerun model training to view the changes.

4. Inspect all five pages, switch Plain / Statistical language, and try a prediction.
5. Check Unknown beside a numeric measurement: its field should clear and disable.
   Uncheck it to restore the value. A change to the inputs clears the previous result.
6. Stop the local app with Ctrl+C before proceeding with any terminal commands.
7. Check your branch with `git status`, stage/commit the update and push your current branch.
   If it is update, merge it into main through a pull request so the existing deployment refreshes.

## Keeping notebooks and generated files aligned
- Edit the app in the %%writefile cell in Cleveland_Streamlit_App.ipynb.
- Other writefile cells generate the theme, dependencies and shared SHAP module.
- Cleveland_Model_Development.ipynb section 8 creates global SHAP files from the saved model.
- train_model.py contains the equivalent training/export workflow for terminal use.
- Commit model/results/SHAP evidence together if you retrain.

## Model behaviour
The binary target, fitted model, model-selection process and predictions are unchanged.
Only the explanation layer, presentation, navigation wording and input behaviour have changed.
SHAP units for the supplied logistic model are log-odds, not percentage points.
The independent masking method does not model correlations or establish causation.

## If the browser keeps an old theme
The project supplies a dark default via .streamlit/config.toml. If you previously selected
a different theme in the app settings, choose the project's theme or dark mode, then reload.
