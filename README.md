# AmesLens

House value intelligence for city halls. A Streamlit app built on the Group 6 boosting project
(AIMS Senegal, MSc Big Data, Machine Learning Skills, Prof. Olushina Olawale Awe).

AmesLens lets a city hall or a tax office:

1. add houses (CSV or Excel file by drag and drop, or one house in a form);
2. see how the data are cleaned, with every correction listed;
3. get a predicted market value for each house from the project's best model (XGBoost), with a reliability flag and an explanation;
4. use a decision dashboard: values by neighbourhood, sales to review, fairness check;
5. update the model with newly recorded sales.

A user guide is built into the app (first page).

## Files

```
app.py                         the Streamlit app
ameslens_core.py               cleaning, model, prediction and explanation
requirements.txt               Python packages
packages.txt                   system library for the boosting model on Streamlit Cloud (OpenMP)
.streamlit/config.toml         colours and settings of the app
data/AmesHousing.csv           reference data (De Cock, 2011) used to train the model
examples/                      two test files: full columns, and key columns only
```

## Deploy on Streamlit Community Cloud

1. Create a new public repository on GitHub (for example `ameslens`).
2. On the repository page, click "Add file", then "Upload files", and drag and drop all the files and folders above,
   keeping the same structure. The `.streamlit` folder is hidden on some computers: if it does not upload, the app
   still works with the default theme.
3. Go to share.streamlit.io, sign in with GitHub, click "Create app", choose the repository, branch `main`
   and main file `app.py`, then "Deploy".

The first start trains the model, which takes a few seconds.

## Run on your computer

```
pip install -r requirements.txt
streamlit run app.py
```

## Keep added sales

Sales added on page 5 last for the session. To keep them, download `added_sales.csv` on that page and upload it to
the `data` folder of the repository. The app then trains on the reference data plus these sales at every start.

## Data

De Cock, D. (2011). Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project.
Journal of Statistics Education 19(3). Data: https://jse.amstat.org/v19n3/decock/
