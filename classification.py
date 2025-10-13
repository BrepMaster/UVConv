import argparse#用来解析命令行参数的模块
import pathlib#用于处理文件路径的模块
import time
import torch
import numpy as np
import os
import random
from pytorch_lightning import Trainer
#它封装了模型的训练过程，使得用户可以不必编写标准的训练循环代码。通过使用 Trainer，您只需要定义模型、数据加载和优化器，剩下的训练/验证/测试循环、日志记录、模型保存等都由 Trainer 自动管理。
from pytorch_lightning.callbacks import ModelCheckpoint#是一个回调函数（Callback），用于在训练过程中保存模型。
from pytorch_lightning.loggers import TensorBoardLogger#是另一个回调函数，用于将训练过程中的数据记录到 TensorBoard 中。
from pytorch_lightning.utilities.seed import seed_everything#用于设置随机种子，以确保实验的可重复性。
#PyTorch Lightning 是一个用于训练和研究深度学习模型的轻量级框架

from datasets.solidletters import SolidLetters
from datasets.fabwave40 import Fabwave40
from datasets.CAD80 import CAD80
from datasets.Traceparts import Traceparts
from net.models import Classification
from net.models import EMACallback

# 固定随机数种子
def seed_torch(seed=42):
    random.seed(seed)   # Python的随机性
    os.environ['PYTHONHASHSEED'] = str(seed)    # 设置Python哈希种子，为了禁止hash随机化，使得实验可复现
    np.random.seed(seed)   # numpy的随机性
    torch.manual_seed(seed)   # torch的CPU随机性，为CPU设置随机种子
    torch.cuda.manual_seed(seed)   # torch的GPU随机性，为当前GPU设置随机种子
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.   torch的GPU随机性，为所有GPU设置随机种子
    torch.backends.cudnn.benchmark = False   # if benchmark=True, deterministic will be False
    torch.backends.cudnn.deterministic = True   # 选择确定性算法

seed_torch()
parser = argparse.ArgumentParser("UV-Net solid model classification")
#创建了一个ArgumentParser对象，这是argparse模块的主体，用于处理命令行参数。括号内的字符串 "UV-Net solid model classification" 是程序的描述
parser.add_argument(
    "traintest", choices=("train", "test"), help="Whether to train or test"
)
#它是必须指定的，并且只能是 "train" 或 "test" 中的一个
parser.add_argument("--dataset", choices=("solidletters","fabwave40","cad80","traceparts"), help="Dataset to train on")
#它指定了要在哪个数据集上进行训练。目前只有一个选项 "solidletters"
parser.add_argument("--dataset_path", type=str, help="Path to dataset")
#它需要一个字符串值，用于指定数据集的路径
parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
#它接受一个整数值，指定了批处理大小，默认值是64
parser.add_argument(
    "--num_workers",
    type=int,
    default=0,
    help="Number of workers for the dataloader. NOTE: set this to 0 on Windows, any other value leads to poor performance",
)
#用于指定数据加载时使用的工作进程数量。
parser.add_argument(
    "--checkpoint",
    type=str,
    default=None,
    help="Checkpoint file to load weights from for testing",
)
#此参数允许用户指定一个检查点文件的路径，该文件包含了模型的权重。这主要用于测试阶段，可以从先前的训练阶段保存的检查点中加载模型权重，以便进行评估或继续训练。如果不提供此参数（即保持默认值None），则不会从检查点加载权重。
parser.add_argument(
    "--experiment_name",
    type=str,
    default="classification",
    help="Experiment name (used to create folder inside ./results/ to save logs and checkpoints)",
)
#，用于存储当前实验的日志文件和检查点。
parser = Trainer.add_argparse_args(parser)

#PyTorch Lightning Trainer类所支持的所有命令行参数添加到已存在的argparse.ArgumentParser对象中。
#这样做的好处是，你可以在命令行中指定Trainer相关的所有设置（比如GPUs数量、epochs数等），而无需在代码中硬编码这些设置。
#简单理解为当前的命令行参数有了Trainer的命令行参数
args = parser.parse_args()
#解析命令行提供的参数，并将解析后的参数保存在args变量中
results_path = (
    pathlib.Path(__file__).parent.joinpath("results").joinpath(args.experiment_name)
)
"""
pathlib.Path(__file__)获取当前脚本文件的路径。
.parent获取该路径的父目录，即脚本所在的目录。
.joinpath("results")在父目录下添加一个名为results的子目录。
.joinpath(args.experiment_name)在results目录下进一步添加以实验名称命名的子目录。
"""
if not results_path.exists():
    results_path.mkdir(parents=True, exist_ok=True)

# Define a path to save the results based date and time. E.g.
# results/args.experiment_name/0430/123103
month_day = time.strftime("%m%d")
hour_min_second = time.strftime("%H%M%S")
checkpoint_callback = ModelCheckpoint(
    monitor="val_loss",
    dirpath=str(results_path.joinpath(month_day, hour_min_second)),
    filename="best",
    save_last=True,
)#通过使用ModelCheckpoint回调，你可以自动地保存训练过程中的关键模型，无需手动干预
accuracy_checkpoint_callback = ModelCheckpoint(
    monitor="val_acc",  # 监控验证准确率
    dirpath=str(results_path.joinpath(month_day, hour_min_second)),
    filename="best_val_acc-{epoch:02d}",  # 动态文件名
    mode='max',
    save_top_k=10, #保存前多少个
    save_last=False,  # 这里可以选择是否保存最后的权重
)
trainer = Trainer.from_argparse_args(
    args,
    callbacks=[checkpoint_callback,accuracy_checkpoint_callback],
    logger=TensorBoardLogger(
        str(results_path), name=month_day, version=hour_min_second,
    ),
    gpus=args.gpus
)

if args.dataset == "solidletters":
    Dataset = SolidLetters
elif args.dataset == "fabwave40":
    Dataset = Fabwave40
elif args.dataset == "cad80":
    Dataset = CAD80
elif args.dataset == "traceparts":
    Dataset = Traceparts
else:
    raise ValueError("Unsupported dataset")

if args.traintest == "train":
    # Train/val
    seed_everything(workers=True,seed=42)
    seed_torch()
    print(
        f"""
-----------------------------------------------------------------------------------
UV-Net Classification
-----------------------------------------------------------------------------------
Logs written to results/{args.experiment_name}/{month_day}/{hour_min_second}

To monitor the logs, run:
tensorboard --logdir results/{args.experiment_name}/{month_day}/{hour_min_second}

The trained model with the best validation loss will be written to:
results/{args.experiment_name}/{month_day}/{hour_min_second}/best.ckpt
-----------------------------------------------------------------------------------
    """
    )
    seed_everything()
    model = Classification(num_classes=Dataset.num_classes())
    train_data = Dataset(root_dir=args.dataset_path, split="train")


    val_data = Dataset(root_dir=args.dataset_path, split="val")
    train_loader = train_data.get_dataloader(
        batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers
    )

    val_loader = val_data.get_dataloader(
        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )
    trainer.fit(model, train_loader, val_loader)
else:
    # Test
    assert (
        args.checkpoint is not None
    ), "Expected the --checkpoint argument to be provided"
    test_data = Dataset(root_dir=args.dataset_path, split="test")
    test_loader = test_data.get_dataloader(
        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )
    model = Classification.load_from_checkpoint(args.checkpoint)
    results = trainer.test(model=model, dataloaders=test_loader, verbose=False)
    print(results)
