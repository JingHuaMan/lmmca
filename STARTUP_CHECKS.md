# Release startup checks

Checked on CPU with Python 3.8 and PyTorch in the existing research environment. These checks establish executable paths, not convergence or paper-result reproduction.

- Standard configuration: instantiated the complete network and executed one forward/backward training batch on a synthetic 16x32x32 three-frame sequence. As expected, one observation did not initialize the 256-observation Oja basis and no evaluable checkpoint was saved.
- Reduced configuration: four synthetic sequences, parent size [2,4,4], R=4, d=2, dense channels [4,8,16,32], coordinate channels [8,8], Oja initialization/buffer 4, accumulation 1. Executed two epochs (eight optimization iterations), including initialization and the joint core/dense training branch.
- Validation: loaded both saved checkpoints, calculated volumetric SSIM and NMI, wrote checkpoint metrics, and copied the highest-SSIM checkpoint to best.pth.
- Testing: loaded best.pth and produced aggregate metrics.json and per_sample.csv.
- Cayley parity: loaded identical parameters into the original and release transforms, set a nonzero gate, and compared three R=80 inputs. Maximum absolute output difference was 0.0.
- Default complete network parameter count: 17,893,343, including the training decoder. The compact inference path skips the dense decoder.
- Python syntax, absence of comment tokens/docstrings, package isolation and ZIP contents were checked. No datasets, checkpoints, experiment outputs, personal paths or caches are included.

The default model and joint-loss settings were cross-checked against the finalized compact main-method training command. The release has a small standalone runner and processed-NIfTI loader; historical framework CLI arguments and paired checkpoint files are not its interface. Full real-data training, CUDA execution, exact resumption, and numerical equality of the entire historical data/metric pipeline have not been established by these startup checks.
