# ML template

1. Put `ML_Template.ipynb` in the same folder as the data file.
2. In the first code cell, set `DATA_FILE` to the file name and `TARGET` to the column to predict
   (`None` uses the last column, `"none"` means no target, so it runs clustering).
3. Kernel > Restart & Run All.

No Jupyter? Edit the same settings at the top of `ml_template.py` and run `python ml_template.py`.

`practice_fire_data.csv` is a test dataset (target `fire`, with a planted leakage column).
