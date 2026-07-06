"""
Spotify Song Mood Classifier
----------------------------
Uses Spotify audio features to classify songs into 5 moods:
  Hype, Chill, Happy, Dark, Focus

Works two ways:
  1. Enter manual audio features (no API key needed)
  2. Look up any real song via Spotify API (free API key at developer.spotify.com)

Usage:
  python mood_classifier.py --train
  python mood_classifier.py --song "Strobe" --artist "deadmau5"
  python mood_classifier.py --features 0.85 0.90 0.70 0.05 0.60 0.07 0.80 0.75
"""

import numpy as np
import pandas as pd
import os
import sys
import argparse
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# ── Constants ─────────────────────────────────────────────────────────────────
MOODS    = ['Hype', 'Chill', 'Happy', 'Dark', 'Focus']
FEATURES = [
    'danceability', 'energy', 'valence', 'acousticness',
    'instrumentalness', 'speechiness', 'loudness_norm', 'tempo_norm'
]
MODEL_PATH  = 'models/mood_model.pkl'
SCALER_PATH = 'models/scaler.pkl'
CHARTS_DIR  = 'charts'
N_PER_MOOD  = 200  # 1,000 samples total


# ── Training Data Generator ───────────────────────────────────────────────────
def generate_training_data(n_per_mood=N_PER_MOOD, seed=42):
    """
    Generates realistic synthetic Spotify audio features per mood.

    Spotify feature ranges:
      danceability, energy, valence, acousticness,
      instrumentalness, speechiness  →  0.0 to 1.0
      loudness  →  -60 to 0 dB (normalized to 0–1 here)
      tempo     →  ~50 to 200 BPM (normalized to 0–1 here)
    """
    rng = np.random.default_rng(seed)

    def clip(arr):
        return np.clip(arr, 0.0, 1.0)

    def norm_loudness(db):
        return clip((db + 60) / 60)

    def norm_tempo(bpm):
        return clip((bpm - 50) / 150)

    # (mean, std) per feature per mood — tuned to real Spotify data
    params = {
        'Hype': {
            'danceability': (0.81, 0.08), 'energy': (0.88, 0.07),
            'valence': (0.63, 0.14), 'acousticness': (0.04, 0.04),
            'instrumentalness': (0.55, 0.25), 'speechiness': (0.07, 0.04),
            'loudness_db': (-5.5, 2.0), 'tempo_bpm': (128, 10),
        },
        'Chill': {
            'danceability': (0.50, 0.12), 'energy': (0.27, 0.10),
            'valence': (0.41, 0.15), 'acousticness': (0.56, 0.20),
            'instrumentalness': (0.46, 0.25), 'speechiness': (0.05, 0.03),
            'loudness_db': (-14.0, 3.5), 'tempo_bpm': (82, 12),
        },
        'Happy': {
            'danceability': (0.72, 0.10), 'energy': (0.68, 0.10),
            'valence': (0.83, 0.09), 'acousticness': (0.22, 0.15),
            'instrumentalness': (0.07, 0.09), 'speechiness': (0.08, 0.04),
            'loudness_db': (-6.5, 2.5), 'tempo_bpm': (118, 14),
        },
        'Dark': {
            'danceability': (0.42, 0.13), 'energy': (0.78, 0.12),
            'valence': (0.15, 0.10), 'acousticness': (0.06, 0.06),
            'instrumentalness': (0.34, 0.28), 'speechiness': (0.07, 0.04),
            'loudness_db': (-6.0, 3.0), 'tempo_bpm': (135, 22),
        },
        'Focus': {
            'danceability': (0.35, 0.12), 'energy': (0.31, 0.12),
            'valence': (0.44, 0.18), 'acousticness': (0.56, 0.22),
            'instrumentalness': (0.79, 0.17), 'speechiness': (0.04, 0.02),
            'loudness_db': (-18.0, 5.0), 'tempo_bpm': (95, 20),
        },
    }

    rows = []
    for mood, p in params.items():
        n = n_per_mood
        df = pd.DataFrame({
            'danceability':     clip(rng.normal(*p['danceability'], n)),
            'energy':           clip(rng.normal(*p['energy'], n)),
            'valence':          clip(rng.normal(*p['valence'], n)),
            'acousticness':     clip(rng.normal(*p['acousticness'], n)),
            'instrumentalness': clip(rng.normal(*p['instrumentalness'], n)),
            'speechiness':      clip(rng.normal(*p['speechiness'], n)),
            'loudness_norm':    norm_loudness(rng.normal(*p['loudness_db'], n)),
            'tempo_norm':       norm_tempo(rng.normal(*p['tempo_bpm'], n)),
            'mood':             mood,
        })
        rows.append(df)

    return pd.concat(rows, ignore_index=True).sample(frac=1, random_state=seed)


# ── Training ──────────────────────────────────────────────────────────────────
def train_model(df):
    X = df[FEATURES]
    y = df['mood']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=4,
        random_state=42,
        class_weight='balanced',
    )
    model.fit(X_train_s, y_train)

    preds = model.predict(X_test_s)
    acc   = accuracy_score(y_test, preds)

    print(f"\n  Trained on {len(X_train)} samples  |  Test accuracy: {acc:.1%}\n")
    print(classification_report(y_test, preds))

    os.makedirs('models', exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print(f"  Model saved  →  {MODEL_PATH}")

    return model, scaler, y_test, preds


# ── Visualizations ────────────────────────────────────────────────────────────
def plot_feature_importance(model):
    os.makedirs(CHARTS_DIR, exist_ok=True)
    importances = pd.Series(model.feature_importances_, index=FEATURES).sort_values()

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ['#1DB954' if i == importances.idxmax() else '#535353' for i in importances.index]
    importances.plot(kind='barh', ax=ax, color=colors)
    ax.set_title('Which audio features matter most?', fontweight='bold', fontsize=13, pad=12)
    ax.set_xlabel('Importance Score')
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    out = f'{CHARTS_DIR}/feature_importance.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Chart saved  →  {out}")


def plot_confusion_matrix(y_test, preds):
    os.makedirs(CHARTS_DIR, exist_ok=True)
    cm = confusion_matrix(y_test, preds, labels=MOODS)

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                xticklabels=MOODS, yticklabels=MOODS, ax=ax,
                linewidths=0.5, linecolor='white')
    ax.set_title('Confusion Matrix — Mood Classifier', fontweight='bold', fontsize=13, pad=12)
    ax.set_ylabel('Actual')
    ax.set_xlabel('Predicted')
    plt.tight_layout()
    out = f'{CHARTS_DIR}/confusion_matrix.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Chart saved  →  {out}")


def plot_prediction(features_dict, mood, probs):
    os.makedirs(CHARTS_DIR, exist_ok=True)

    radar_keys = ['danceability', 'energy', 'valence', 'acousticness', 'instrumentalness']
    radar_vals = [features_dict.get(k, 0.5) for k in radar_keys]
    radar_vals_closed = radar_vals + radar_vals[:1]
    angles = np.linspace(0, 2 * np.pi, len(radar_keys), endpoint=False).tolist()
    angles_closed = angles + angles[:1]

    fig = plt.figure(figsize=(12, 5))
    fig.suptitle('Spotify Mood Classifier — Prediction', fontweight='bold', fontsize=14, y=1.01)

    # Radar chart
    ax1 = fig.add_subplot(121, polar=True)
    ax1.plot(angles_closed, radar_vals_closed, 'o-', lw=2, color='#1DB954')
    ax1.fill(angles_closed, radar_vals_closed, alpha=0.25, color='#1DB954')
    ax1.set_xticks(angles)
    ax1.set_xticklabels(radar_keys, size=9)
    ax1.set_ylim(0, 1)
    ax1.set_yticks([0.25, 0.50, 0.75])
    ax1.set_yticklabels(['0.25', '0.50', '0.75'], size=7)
    ax1.set_title('Audio Feature Profile', fontweight='bold', pad=15)

    # Probability bars
    ax2 = fig.add_subplot(122)
    mood_labels = sorted(probs.keys(), key=lambda m: probs[m])
    prob_vals   = [probs[m] for m in mood_labels]
    bar_colors  = ['#1DB954' if m == mood else '#B3B3B3' for m in mood_labels]
    bars = ax2.barh(mood_labels, prob_vals, color=bar_colors, height=0.5)
    for bar, val in zip(bars, prob_vals):
        ax2.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                 f'{val:.1%}', va='center', fontsize=10)
    ax2.set_xlim(0, 1.15)
    ax2.set_title(f'Mood Probabilities\nPredicted: {mood}', fontweight='bold')
    ax2.set_xlabel('Probability')
    ax2.spines[['top', 'right']].set_visible(False)

    plt.tight_layout()
    out = f'{CHARTS_DIR}/prediction.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Chart saved  →  {out}")


# ── Prediction ────────────────────────────────────────────────────────────────
def predict(features_dict):
    if not os.path.exists(MODEL_PATH):
        print("\n  No trained model found. Run:  python mood_classifier.py --train\n")
        sys.exit(1)

    model  = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    vec   = np.array([[features_dict[f] for f in FEATURES]])
    vec_s = scaler.transform(vec)

    mood  = model.predict(vec_s)[0]
    probs = dict(zip(model.classes_, model.predict_proba(vec_s)[0]))

    print(f"\n  Predicted Mood : {mood}")
    print(f"  Confidence     : {probs[mood]:.1%}\n")
    print("  Full Breakdown:")
    for m, p in sorted(probs.items(), key=lambda x: -x[1]):
        bar = '█' * int(p * 25)
        print(f"    {m:<8}  {bar:<25}  {p:.1%}")

    plot_prediction(features_dict, mood, probs)
    return mood, probs


# ── Spotify API (optional) ────────────────────────────────────────────────────
def get_spotify_features(track_name, artist_name=None):
    """
    Fetch real audio features from the Spotify API.

    Setup (free):
      1. Go to https://developer.spotify.com/dashboard
      2. Create an app → copy Client ID and Client Secret
      3. Set env vars:
           export SPOTIFY_CLIENT_ID=your_id
           export SPOTIFY_CLIENT_SECRET=your_secret
      4. pip install spotipy
    """
    try:
        import spotipy
        from spotipy.oauth2 import SpotifyClientCredentials
    except ImportError:
        print("\n  spotipy not installed. Run:  pip install spotipy\n")
        return None

    client_id     = os.environ.get('SPOTIFY_CLIENT_ID')
    client_secret = os.environ.get('SPOTIFY_CLIENT_SECRET')

    if not client_id or not client_secret:
        print("\n  Spotify API keys not set.")
        print("  Get free keys at: https://developer.spotify.com/dashboard")
        print("  Then set: SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET\n")
        return None

    sp = spotipy.Spotify(auth_manager=SpotifyClientCredentials(
        client_id=client_id,
        client_secret=client_secret,
    ))

    query = f'track:{track_name}'
    if artist_name:
        query += f' artist:{artist_name}'

    results = sp.search(q=query, type='track', limit=1)
    items   = results['tracks']['items']

    if not items:
        print(f"\n  No track found: {track_name}")
        return None

    track    = items[0]
    track_id = track['id']
    label    = f"{track['name']} by {track['artists'][0]['name']}"
    af       = sp.audio_features([track_id])[0]

    if not af:
        print("  Could not fetch audio features from Spotify.")
        return None

    mins, secs = divmod(af['duration_ms'] // 1000, 60)
    print(f"\n  Found  : {label}")
    print(f"  Length : {mins}:{secs:02d}")

    features = {
        'danceability':     af['danceability'],
        'energy':           af['energy'],
        'valence':          af['valence'],
        'acousticness':     af['acousticness'],
        'instrumentalness': af['instrumentalness'],
        'speechiness':      af['speechiness'],
        'loudness_norm':    float(np.clip((af['loudness'] + 60) / 60, 0, 1)),
        'tempo_norm':       float(np.clip((af['tempo'] - 50) / 150, 0, 1)),
    }

    print("\n  Raw Audio Features:")
    for k, v in features.items():
        print(f"    {k:<22}  {v:.3f}")

    return features, label


# ── CLI ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description='Spotify Song Mood Classifier',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Train the model (required first):
    python mood_classifier.py --train

  Classify a real song (requires Spotify API keys + spotipy):
    python mood_classifier.py --song "Strobe" --artist "deadmau5"
    python mood_classifier.py --song "Sicko Mode" --artist "Travis Scott"
    python mood_classifier.py --song "Clair de Lune" --artist "Debussy"

  Classify with manual features (0.0 to 1.0 each):
    python mood_classifier.py --features 0.85 0.90 0.70 0.05 0.60 0.07 0.80 0.75

Feature order: danceability  energy  valence  acousticness  instrumentalness  speechiness  loudness_norm  tempo_norm
        """
    )
    parser.add_argument('--train',    action='store_true',
                        help='Generate data and train the model')
    parser.add_argument('--song',     type=str,
                        help='Song name to look up via Spotify API')
    parser.add_argument('--artist',   type=str,
                        help='Artist name (improves search accuracy)')
    parser.add_argument('--features', nargs=8, type=float, metavar='F',
                        help='8 manual feature values (see feature order above)')

    args = parser.parse_args()

    # Default: train if nothing specified
    if args.train or (not args.song and not args.features):
        print("=" * 55)
        print("  Spotify Mood Classifier — Training")
        print("=" * 55)
        df = generate_training_data()
        dist = df['mood'].value_counts()
        print(f"\n  Generated {len(df)} training samples")
        print(f"  Mood distribution:\n{dist.to_string()}\n")
        model, scaler, y_test, preds = train_model(df)
        plot_feature_importance(model)
        plot_confusion_matrix(y_test, preds)
        print("\n  Done. Run with --song or --features to classify a song.")

    elif args.song:
        print("=" * 55)
        print("  Spotify Mood Classifier — Song Lookup")
        print("=" * 55)
        result = get_spotify_features(args.song, args.artist)
        if result:
            features, label = result
            print(f"\n  Classifying: {label}")
            predict(features)

    elif args.features:
        print("=" * 55)
        print("  Spotify Mood Classifier — Manual Input")
        print("=" * 55)
        features = dict(zip(FEATURES, args.features))
        print("\n  Input Features:")
        for k, v in features.items():
            print(f"    {k:<22}  {v:.3f}")
        predict(features)


if __name__ == '__main__':
    main()
