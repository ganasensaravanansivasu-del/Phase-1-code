# W/Cu monoblock PINN (DeepXDE)

This is a DeepXDE rewrite of the latest `master` code (the merged `colab_edit` formulation). One network predicts temperature and both displacement components together.

## Problem

- Domain: `x* ∈ [0, 1]`, `y* ∈ [-1, 1]`, with the cooling-channel hole removed
- Layers: CuCrZr, Cu, three FGM layers, tungsten
- Top wall: heat flux `10 MW/m²`
- Bottom and right walls: insulated
- Left wall: symmetry
- Cooling wall: convection to `293 K`
- Interfaces: continuity of temperature, heat flux, displacement, and traction
- Hard initial condition: `T* = u* = v* = 0` at `t* = 0`

## Layout

| File | Role |
| --- | --- |
| `config.py` | Scales, geometry, hyperparameters |
| `materials.py` | Temperature-dependent properties |
| `geometry.py` | DeepXDE CSG domain and sampling |
| `network.py` | Fourier-feature network and attention weights |
| `physics.py` | PDE, boundary, and interface residuals |
| `problem.py` | `dde.data.TimePDE` assembly |
| `train.py` | Curriculum, Adam, SWA, L-BFGS switch |
| `plotting.py` | Training history and field maps |
| `inference.py` | Field prediction |
| `main.py` | Training entry point |
| `W_Cu_Monoblock_DeepXDE.ipynb` | Colab notebook |

## Run

```bash
pip install -r requirements.txt
python main.py
python main.py --smoke
python smoke_test.py
```

In Colab, open `W_Cu_Monoblock_DeepXDE.ipynb` and run the cells in order.

## Mapping from the original files

| Original | DeepXDE rewrite |
| --- | --- |
| `losses_updated.py` | `physics.py` residuals used by `TimePDE` |
| `sampling_updated.py` | `geometry.py` |
| `network_updated.py` | `network.py` (`MonoblockNet`) |
| `trainer.py` | `train.py` callbacks around `dde.Model.train` |
| `material_props.py` | `materials.py` |
| `plotting.py` / `inference.py` | same names, plus the field snapshots kept in `pinn_results` |
