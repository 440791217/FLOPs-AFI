# FLOP-APFI

FLOP-APFI is a research prototype for fault injection and robustness analysis in YOLO-based object detection models. It profiles a model, estimates layer-level computational information, generates fault cases, injects faults through PyTorch forward hooks, and stores experiment data for later analysis.

The repository is intended for research and experimental use.

## Features

- YOLO model loading through Ultralytics
- Model-module profiling with PyTorch hooks
- Layer-level FLOPs analysis
- Synthetic neuron fault generation and injection
- COCO dataset integration
- Configurable fault modes, injection counts, data formats, and bit-fault models
- JSON-based experiment records and results
- Optional mitigation-related analysis modules

## Repository Layout

| File or module | Purpose |
| --- | --- |
| `ApFiFlow.py` | Main experiment pipeline and executable entry point |
| `ApFiConfig.py` | Experiment configuration |
| `ApFiProfiler.py` | Model structure and layer profiling |
| `ApFiFLOPs.py` | FLOPs and layer-information processing |
| `ApFiFaults.py` | Fault-case generation |
| `ApFiHook.py` | Forward-hook-based fault injection |
| `ApFiCoCoData.py` | COCO dataset preparation |
| `ApFiDataLoader.py` | CSV, Excel, JSON, and TXT loading utilities |
| `ApFiUtils.py` | Shared utilities and COCO helpers |
| `ApFiMitigation.py` | Fault mitigation configurations and support code |
| `ApFiMatch.py` and `ApiClassify*.py` | Result matching and classification utilities |
| `ApFiValueRange*.py` | Value-range analysis |
| `ApFiFlow_v1.py`, `ApFiMatch_v1.py`, and files containing `copy` or `old` | Earlier experimental versions |

## Requirements

Use Python 3.9 or newer. The implementation requires PyTorch, Ultralytics, NumPy, pandas, PyYAML, and openpyxl when Excel files are used.

```bash
python -m pip install torch torchvision ultralytics numpy pandas pyyaml openpyxl
```

For GPU execution, install the PyTorch build recommended for the CUDA version on your system.

## Required External Resources

Prepare a YOLO checkpoint, a COCO dataset installation with a valid dataset YAML file, the image directories referenced by that YAML file, a writable output directory, and any layer-information or FLOPs metadata required by the selected model. Large checkpoints and datasets should generally be managed outside the Git repository or through Git LFS.

## Configuration

Edit `ApFiConfig.py` before running an experiment. Important settings include `modelName`, `dataYaml`, `dataformat`, `injTimes`, `mode`, `faultType`, `bfm`, and `clearFlag`.

The executable section of `ApFiFlow.py` also defines the model checkpoint and output directory. Update `rootPath` so it points to the local repository or an appropriate experiment workspace. The current source contains machine-specific Windows paths, which must be replaced with paths valid on your system.

## Running an Experiment

From the repository root, run:

```bash
python ApFiFlow.py
```

The pipeline loads COCO metadata, loads the configured YOLO checkpoint, profiles the model, computes or loads FLOPs information, generates fault descriptions, runs inference with fault injection, and writes updated fault records and prediction results to the configured output directory.

A typical local setup is:

```text
project/
├── ApFiFlow.py
├── ApFiConfig.py
├── models/
│   └── yolov12m.pt
├── out/
└── ...
```

## Programmatic Use

The main workflow is exposed through `ApFiFlow.main`:

```python
import ApFiConfig
import ApFiFlow

ApFiFlow.main(
    modelName=ApFiConfig.modelName,
    modelPath="models/yolov12m.pt",
    outDir="out",
    dataformat=ApFiConfig.dataformat,
    injTimes=ApFiConfig.injTimes,
    mode=ApFiConfig.mode,
    faultType=ApFiConfig.faultType,
    bfm=ApFiConfig.bfm,
    injLevel=ApFiConfig.INJ_LEVEL_SUBMODULE,
)
```

## Output and Reproducibility

Fault cases are stored as JSON records containing the selected image, fault parameters, injection status, and prediction results. Record the source revision, model checkpoint, dataset revision, configuration values, output directory, and Python, PyTorch, Ultralytics, and CUDA versions for each experiment.

## Limitations

- This is an experimental research codebase and does not currently provide a packaged command-line interface.
- Several paths and model names are configured directly in source files.
- Supported architectures and metadata formats depend on the profiling and FLOPs modules.
- Large injection counts can require substantial computation and storage.
- Model checkpoints and datasets are not included.

## Citation

If you use this code in academic work, cite the associated paper and include the repository revision used for the experiment.

## License

No license file is currently included. Add an appropriate open-source license before distributing the repository publicly.
