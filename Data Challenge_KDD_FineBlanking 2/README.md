# Knowledge Discovery on a Fine-Blanking Line

A hands-on Jupyter exercise of about 120 minutes for the course **"Artificial Intelligence in
Industrial Applications"**. You play the data scientist. A fine-blanking production line hands you a
**raw data export with cryptic channel codes** and a small **dossier of plant documents**. You then run
the full **Knowledge Discovery in Databases (KDD)** process to make sense of it:

**Selection → Preprocessing → Transformation → Data Mining → Interpretation.**

You answer two questions that a real maintenance and quality engineer would ask:

- **(Q1) Can we *see* the punch wearing out from the sensor signals?**
- **(Q2) Can we *predict* whether a part is good from the process signals?**

> **Detective work:** the export's measurement columns are anonymised codes such as `sig_01` and
> `qc_01`. Your **first task in Step 1** is to *decode* them. You do this by reading the documents in the
> `docs/` folder. It is just like figuring out a real plant's data on your first day.

## Files

| File | What it is |
|---|---|
| `KDD_FineBlanking_Exercise.ipynb` | **Your notebook.** Work through it top to bottom and fill the `# TODO` gaps. |
| `data/line_export.csv` | The raw export. One row per press stroke, with coded channels. |
| `data/material_properties.csv` | A small lookup table you will merge in. |
| `data/qc_second_batch.csv` | A second batch of quality measurements that "arrives later". You use it in Step 4.5 to try improving your model with more data. |
| `docs/` | The **process dossier**: a maintenance log, material certificates, and a quality-lab memo. Read these in Step 1 to decode the data. |


## Setup

You need Python 3.9 or newer and a few libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook        # then open KDD_FineBlanking_Exercise.ipynb
```

Anaconda users already have these libraries. Just launch Jupyter.

## How to work through it

1. Run the cells **in order from the top**. Use `Shift`+`Enter`.
2. In **Step 1**, open the three documents in the **`docs/`** folder. Use them to build the data
   dictionary, the `rename_map`, that decodes the channels.
3. Some code cells contain a `# TODO`. Replace the `...` with the line described in the comment. Then run
   the cell. The expected output is described in the markdown above each cell.
4. The notebook has the five KDD steps plus a warm-up in **Step 0**, an iteration step in **Step 4.5**
   where you improve your model, and a final **open task in Step 6** where you choose your own question.
5. Watch for the **🎯 milestones**. At each one the class stops to discuss and a few groups present their
   work. You will often have a choice of what to try.
