"""Download Kaggle data. Needs your own Kaggle token: https://www.kaggle.com/settings -> Create New Token
-> save as ~/.kaggle/kaggle.json (or set KAGGLE_USERNAME / KAGGLE_KEY).
You must also click 'Join / accept rules' on each competition page once.
Slugs below are my best recollection -- check them on kaggle.com if a download fails.
"""
import subprocess, sys, zipfile, pathlib

COMPETITIONS = ["petfinder-adoption-prediction", "petfinder-pawpularity-score"]
DATASETS = ["kemical/kickstarter-projects"]  # crowdfunding text + outcomes (optional)
RAW = pathlib.Path("data/raw")


def run(cmd):
    print(">", " ".join(cmd)); subprocess.run(cmd, check=True)


def unzip_all(folder):
    for z in folder.glob("*.zip"):
        with zipfile.ZipFile(z) as f:
            f.extractall(folder / z.stem)


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    for c in COMPETITIONS:
        try:
            run(["kaggle", "competitions", "download", "-c", c, "-p", str(RAW / c)])
            unzip_all(RAW / c)
        except subprocess.CalledProcessError:
            print(f"!! could not download {c} (accepted the rules? slug correct?)", file=sys.stderr)
    for d in DATASETS:
        try:
            run(["kaggle", "datasets", "download", "-d", d, "-p", str(RAW / d.split('/')[1]), "--unzip"])
        except subprocess.CalledProcessError:
            print(f"!! could not download {d}", file=sys.stderr)
    # convenience copy used by pawfund.profile_model
    src = RAW / "petfinder-adoption-prediction" / "petfinder-adoption-prediction" / "train" / "train.csv"
    alt = RAW / "petfinder-adoption-prediction" / "train" / "train.csv"
    for p in (src, alt):
        if p.exists():
            (RAW / "train.csv").write_bytes(p.read_bytes()); print("copied", p, "-> data/raw/train.csv"); break
