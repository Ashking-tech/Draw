# Inkcurve

Turn line art and anime stills into Desmos graphs made of cubic Bézier curves.

**1. Upload an image**

<img src="imgs/pasted%20file_2.png" alt="An uploaded image next to its extracted line art" width="100%">

<p align="center"><b>↓</b></p>

**2. Get a Desmos graph**

<img src="imgs/pasted%20file.png" alt="The same drawing plotted as Bézier curves in Desmos" width="100%">

Upload an image, get clean black strokes, and plot each one as a parametric equation. Everything up to plotting runs locally.

Inkcurve is also an experiment: **can a small trained model match classical curve fitting with fewer strokes?** So far, not on accuracy.

## Quick start

You need Python 3.11+.

```bash
git clone <repo-url> inkcurve
cd inkcurve
python -m venv .venv
.venv/bin/pip install -e ".[dev,ml]"
.venv/bin/dcomp demo --device cpu
```

Open <http://127.0.0.1:8766>, upload an image and pick a curve method.

The command is still called `dcomp`, the project's earlier name.

To use **Plot in Desmos**, copy `.env.example` to `.env` and set `DESMOS_API_KEY`.

### Command line

```bash
.venv/bin/dcomp classical assets/samples/lineart.png \
  -o out/lineart.json --max-strokes 200
```

This uses classical fitting, so it needs no trained model.

## How it works

```text
image → line map (XDoG) → curve fitting → stroke JSON → Desmos
```

| Method | What it does |
|---|---|
| `classical` | Traces the line skeleton and fits cubic curves to it |
| `model` | A CNN + transformer (about 7M parameters) predicts curves patch by patch |
| `hybrid` | Ranks classical curves by how much of the drawing they cover. The demo's default |

Model checkpoints are not included in the repository. To use `model`, you have to train one first.

## Results

On the frozen test set, with a cap of 200 strokes:

| Method | F1@2px (higher is better) | Chamfer px (lower is better) | Average strokes |
|---|---:|---:|---:|
| Classical | **0.909** | **0.80** | 176.7 |
| Model (`anime_v2`) | 0.601 | 2.37 | 93.2 |

The model uses about half as many strokes but is much less accurate, so these two rows are not an equal-budget comparison. On the validation set with a cap of 100, the model with refinement reaches 0.675 (about 79 strokes) against 0.790 for classical (about 100).

## Documentation

- [Development guide](docs/DEVELOPMENT.md): architecture, training, evaluation
- [Contributing](CONTRIBUTING.md)
- [Product plan](plan.md) and [technical decisions](goal.md)

## License

[MIT](LICENSE). The license covers the code, not any artwork or datasets you use with it.

Inkcurve is not affiliated with Desmos.
