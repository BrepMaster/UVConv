import pathlib
import string
import os
import torch
from sklearn.model_selection import train_test_split

from datasets.base import BaseDataset

def _get_filenames(root_dir, filelist):
    #_get_filenames 的作用是从指定的根目录及其所有子目录中寻找后缀为 .bin 的文件，并且这些文件的文件名（不带扩展名）必须出现在指定的文件列表文件中
    #(根目录,文件列表名)
    #root_dir是一个对象
    #filelist是一个字符串
    with open(str(root_dir / f"{filelist}"), "r") as f:
        file_list = [x.strip() for x in f.readlines()]

    files = list(
        x
        for x in root_dir.rglob(f"*.bin")#搜索根目录 root_dir 及其所有子目录中后缀为 .bin 的文件
        #rglob 是 Python 标准库 pathlib 中的一个方法，用于递归地在指定目录及其所有子目录中匹配文件。
        if x.stem in file_list#stem 属性可以获取到文件名部分 "file"，而不包括扩展名 .txt
        #if util.valid_font(x) and x.stem in file_list
    )
    return files


CHAR2LABEL = {
    'Bearings':0,
    'Bolts':1,
    'Boxes':2,
    'Brackets':3,
    'Bushing':4,
    'Bushing_Damping_Liners':5,
    'Collets':6,
    'Cotter_Pin':7,
    'External Retaining Rings':8,
    'Eyesbolts With Shoulders':9,
    'Gasket':10,
    'Gear Rod Stock':11,
    'Gears':12,
    'Grommets':13,
    'HeadlessScrews':14,
    'Hex_Head_Screws':15,
    'Holebolts With Shoulders':16,
    'Idler Sprocket':17,
    'Keyway_Shaft':18,
    'Machine_Key':19,
    'Miter Gear Set Screw':20,
    'Nuts':21,
    'Pipe_Fittings':22,
    'Pipe_Joints':23,
    'Pipes':24,
    'Rectangular Gear Rack':25,
    'Rollers':26,
    'Routing EyeBolts Bent Closed Eye':27,
    'Shaft_Collar':28,
    'Sleeve Washers':29,
    'Slotted_Flat_Head_Screws':30,
    'Socket-Connect Flanges':31,
    'Socket_Head_Screws':32,
    'Sprocket Taper-Lock Bushing':33,
    'Strut Channel Floor Mount':34,
    'Strut Channel Side-Side':35,
    'Tag Holder':36,
    'Thumb_Screws':37,
    'Wide Grip External Retaining Ring':38,
    'Washers':39
}

def _char_to_label(char):#返回指定字符所对应的下标
    return CHAR2LABEL[char]


class Fabwave40(BaseDataset):
    @staticmethod
    def num_classes():#返回类的数量
        return 40

    def __init__(
        self,
        root_dir,
        split="train",
        center_and_scale=True,
        random_rotate=False,
    ):
        """
        Load the SolidLetters dataset

        Args:
            root_dir (str): Root path to the dataset
            split (str, optional): Split (train, val, or test) to load. Defaults to "train".
            center_and_scale (bool, optional): Whether to center and scale the solid. Defaults to True.
            random_rotate (bool, optional): Whether to apply random rotations to the solid in 90 degree increments. Defaults to False.
            root_dir:数据集的根路径
            split:默认是train 可选 train,val或者test
            center_and_scale:数据是否居中和放缩
            random_rotate:是否随机旋转
        """
        assert split in ("train", "val", "test")
        #断言语句，用于在编程中进行条件检查和错误处理。它的作用是确保变量 split 的值在给定的元组 ("train", "val", "test") 中
        path = pathlib.Path(root_dir)#创建了一个 pathlib.Path 对象
        print(path)
        self.random_rotate = random_rotate
        if split in ("train", "val"):
            file_paths = _get_filenames(path, filelist="train.txt")
            #exit()
            # The first character of filename must be the alphabet
            labels = [_char_to_label(os.path.basename(fn).rsplit('_', 1)[0]) for fn in file_paths]
            train_files, val_files = train_test_split(
                file_paths, test_size=0.2, random_state=42, stratify=labels,
            )
            #random_state: 这个参数控制随机划分数据集时的随机种子
            #stratify: 这个参数用于指定按照某个数组（通常是类标签）进行分层抽样，以确保训练集和测试集中各类别的比例与原始数据集中的比例一致。
            #在分类问题中特别有用，可以避免某一类别在训练集或测试集中过度表示或不足表示的情况。将具有类标签的数组传递给 stratify 参数即可实现分层抽样。
            #train_test_split 函数将文件路径分割成训练集 (train_files) 和验证集 (val_files)，其中验证集占总数据的 20%
            if split == "train":
                file_paths = train_files
            elif split == "val":
                file_paths = val_files
        elif split == "test":
            file_paths = _get_filenames(path, filelist="test.txt")
        print(f"Loading {split} data...")
        self.load_graphs(file_paths, center_and_scale)#这里使用的是父亲的方法
        print("Done loading {} files".format(len(self.data)))

    def load_one_graph(self, file_path):
        # Load the graph using base class method
        sample = super().load_one_graph(file_path)#调用了基类方法 super().load_one_graph(file_path) 来加载图形数据
        # Additionally get the label from the filename and store it in the sample dict
        sample["label"] = torch.tensor([_char_to_label(file_path.stem.rsplit('_', 1)[0])]).long()
        #stem[0]是获得文件名
        #_char_to_label(file_path.stem[0])获得对应的索引
        return sample

    def _collate(self, batch):
        collated = super()._collate(batch)
        collated["label"] =  torch.cat([x["label"] for x in batch], dim=0)
        #这段代码的作用是将一个批次（batch）中的样本的标签（label）整合成一个张量，并将其加入到整合后的数据字典中。
        return collated
