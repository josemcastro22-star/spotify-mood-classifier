# Spotify Song Mood Classifier

A machine learning model that classifies songs into 5 moods based on Spotify audio features — no manual tagging, no guessing. Feed it a song and it tells you the vibe.

**95% test accuracy** across 1,000 training samples using a Random Forest classifier.

---

## Moods

| Mood | What it sounds like |
|------|-------------------|
| **Hype** | EDM, rave, high-energy bangers |
| **Chill** | Lofi, ambient, mellow background music |
| **Happy** | Pop, feel-good, upbeat |
| **Dark** | Metal, dark electronic, industrial |
| **Focus** | Classical, jazz, instrumental study music |

---

## How It Works

Spotify exposes audio features for every song in their catalog — things like how danceable a track is, how much energy it has, whether it sounds acoustic, and its tempo. This project trains a Random Forest classifier on those features to predict mood.

Features used:
- `danceability` — how suitable the track is for dancing (0–1)
- `energy` — intensity and activity level (0–1)
- `valence` — musical positivity (0–1)
- `acousticness` — whether the track is acoustic (0–1)
- `instrumentalness` — likelihood the track has no vocals (0–1)
- `speechiness` — presence of spoken words (0–1)
- `loudness` — overall loudness in dB (normalized)
- `tempo` — BPM (normalized)

---

## Results

```
Test accuracy: 95.0%

              precision    recall  f1-score
       Chill       0.92      0.88      0.90
        Dark       0.98      1.00      0.99
       Focus       0.88      0.93      0.90
       Happy       0.98      1.00      0.99
        Hype       1.00      0.95      0.97
```

![Feature Importance](charts/feature_importance.png)
![Confusion Matrix](charts/confusion_matrix.png)

---

## Setup

```bash
git clone https://github.com/josemcastro22-star/spotify-mood-classifier
cd spotify-mood-classifier
pip install -r requirements.txt
```

---

## Usage

### Train the model
```bash
python mood_classifier.py --train
```
Generates 1,000 samples, trains the model, saves charts to `charts/` and model to `models/`.

### Classify a real song (requires Spotify API keys)
```bash
python mood_classifier.py --song "Strobe" --artist "deadmau5"
python mood_classifier.py --song "Blinding Lights" --artist "The Weeknd"
python mood_classifier.py --song "Clair de Lune" --artist "Debussy"
```

### Classify with manual feature values
```bash
# Feature order: danceability energy valence acousticness instrumentalness speechiness loudness_norm tempo_norm
python mood_classifier.py --features 0.85 0.92 0.65 0.03 0.70 0.06 0.92 0.52
```

---

## Spotify API Setup (free)

1. Go to [developer.spotify.com/dashboard](https://developer.spotify.com/dashboard)
2. Create a free app — copy the Client ID and Client Secret
3. Set environment variables:
```bash
export SPOTIFY_CLIENT_ID=your_client_id
export SPOTIFY_CLIENT_SECRET=your_client_secret
```
4. Install spotipy: `pip install spotipy`

---

## CI/CD

GitHub Actions retrains the model and uploads charts as artifacts every time `mood_classifier.py` is updated. See `.github/workflows/train.yml`.

---

## Stack

- **Python** — core language
- **Scikit-learn** — Random Forest classifier
- **Pandas / NumPy** — data processing
- **Matplotlib / Seaborn** — visualizations
- **Spotipy** — Spotify API client
- **GitHub Actions** — automated retraining pipeline
