"""Public UCI archives. No data are redistributed."""
from pathlib import Path
import urllib.request
import zipfile
import numpy as np

TASKS = {
    30: ('CMC', 'contraceptive+method+choice', 'cmc.data'),
    52: ('Ionosphere', 'ionosphere', 'ionosphere.data'),
    94: ('Spambase', 'spambase', 'spambase.data'),
    146: ('Satellite', 'statlog+landsat+satellite', 'sat.trn sat.tst'),
    149: ('Vehicle', 'statlog+vehicle+silhouettes', ' '.join('xa'+s+'.dat' for s in 'abcdefghi')),
    151: ('Sonar', 'connectionist+bench+sonar+mines+vs+rocks', 'sonar.all-data'),
    159: ('MAGIC', 'magic+gamma+telescope', 'magic04.data'),
    186: ('Red wine', 'wine+quality', 'winequality-red.csv'),
    236: ('Seeds', 'seeds', 'seeds_dataset.txt'),
    267: ('Banknote', 'banknote+authentication', 'data_banknote_authentication.txt')
}


def load(task, directory):
    name, slug, files = TASKS[task]
    path = Path(directory) / f'{task}.zip'
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f'https://archive.ics.uci.edu/static/public/{task}/{slug}.zip'
        with urllib.request.urlopen(url, timeout=60) as src:
            path.write_bytes(src.read())
    with zipfile.ZipFile(path) as z:
        sep = None if task in (146, 149, 236) else ';' if task == 186 else ','
        rows = np.vstack([np.loadtxt(z.open(f), delimiter=sep, dtype=str,
                                      skiprows=int(task == 186)) for f in files.split()])
    x = rows[:, :-1].astype(float)
    _, keep = np.unique(x, axis=0, return_index=True)
    keep.sort()
    y = np.unique(rows[keep, -1], return_inverse=True)[1]
    return x[keep], y
