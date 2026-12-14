BIRD SOUND CLASSIFICATION UNDER NOISE
First run in VS Code on Windows

You need VS Code, 64-bit Python 3.14, internet access and about 5 GB of
free space. A CPU is enough.

1. Open the project

Extract the ZIP. In VS Code, choose File > Open Folder and select the
folder containing this README.txt, requirements.txt and predict.py.
Choose Terminal > New Terminal and select PowerShell.

Paste one command at a time. Press Enter and wait for it to finish
before running the next one.

2. Set up Python

py -3.14 -V
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu

If Windows cannot find py, install Python 3.14 from python.org and reopen
VS Code. You can skip environment activation.

3. Check the installation

.\.venv\Scripts\python.exe -B .\smoke_test.py

The test uses temporary sounds. Look for "Synthetic end-to-end check passed."

4. Download the recordings used in the paper

.\.venv\Scripts\python.exe -B -m birdnoise.datasets --data .\data

This creates the data folder and downloads about 1.42 GB of audio.
Wait for verification of 360 bird recordings and 70 background recordings.
If the download stops, run the same command again to resume.

5. Train and evaluate the four models

.\.venv\Scripts\python.exe -B -m birdnoise --data .\data --output .\run

The program prepares the clips, adds noise, extracts features and runs
all experiments for three SVMs and a CNN. Expect 2,146 five-second clips
from 359 usable recordings. Wait for "Saved scores to run\metrics.csv".

6. Reproduce the comparison with the original models

Run the original version on the same data, then compare the results.
Skip this step if you only want the revised models.

.\.venv\Scripts\python.exe -B -m baseline --data .\data --output .\original
.\.venv\Scripts\python.exe -B .\compare.py --original .\original --revised .\run

7. View the results and graphs

Show accuracy and macro F1 for the four models on clean recordings.

Import-Csv .\run\metrics.csv | Where-Object experiment -eq clean | Format-Table model,accuracy,macro_f1

Open run\metrics.csv for all experiments. A score of 0.846 means 84.6%.
If you completed step 6, run\version_comparison.csv shows how the scores
changed. Keep the other data files with each run for checking the results.

The full run in step 5 saves three graphs in the run folder.

clean_confusions.png    Which species each model confused (percent by row)
noise_robustness.png    Macro F1 as background noise increases
learning_curves.png     Macro F1 as training recordings increase

The species labels are WT (Wood Thrush), NC (Northern Cardinal),
TT (Tufted Titmouse), RW (Red-winged Blackbird), AC (American Crow)
and CS (Chipping Sparrow). Shaded bands show 95% confidence intervals.

To rebuild just the graphs from saved scores without retraining, run

.\.venv\Scripts\python.exe -B -m birdnoise.plots .\run

8. Save a model and try a prediction

The first command trains and saves a CNN on all recordings. The second
tests it on a Wood Thrush from the training set. Use step 7 for test scores.

.\.venv\Scripts\python.exe -B .\predict.py --fit .\data --model .\my-birds.pt
.\.venv\Scripts\python.exe -B .\predict.py --model .\my-birds.pt .\data\xc\XC1001801.mp3

To try your own recording, replace the MP3 path with a quoted path to a
WAV, MP3, FLAC or OGG file with at least five seconds of non-silent audio.
The model always chooses from the six species in the study.

RUNNING AGAIN

Reopen the same folder in PowerShell. Reuse the environment and data.
For another experiment, use new names for run, original and my-birds.pt
and use those names in the remaining commands.

OPTIONAL: COLLECT A DIFFERENT DATASET

To create new recording lists, start in a fresh copy of the project.
Use this command instead of step 4, then continue with step 5.

.\.venv\Scripts\python.exe -B -m baseline.datasets fetch --data .\data

This creates new birds.csv and noise.csv files. Counts and scores may
differ from the paper. In step 8, use an MP3 from your new collection.
