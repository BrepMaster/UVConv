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
    with open(str(root_dir / f"{filelist}"), "r",encoding='utf-8') as f:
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
    'PLC': 0,
    'V带轮': 1,
    '位移台': 2,
    '光纤传感器': 3,
    '卡销': 4,
    '吊环': 5,
    '同步带': 6,
    '固体环': 7,
    '垫圈': 8,
    '多楔带轮': 9,
    '夹钳': 10,
    '定位导向零件': 11,
    '定位销': 12,
    '定位销用衬套': 13,
    '密封圈': 14,
    '导向轴': 15,
    '导向轴支座': 16,
    '导轨内嵌式直线模组': 17,
    '工业滑轨': 18,
    '带座轴承': 19,
    '带挡块螺钉': 20,
    '平皮带': 21,
    '平键': 22,
    '弹簧': 23,
    '悬臂销': 24,
    '手柄': 25,
    '拉手': 26,
    '按钮开关': 27,
    '挡圈': 28,
    '接近传感器': 29,
    '控制阀': 30,
    '插销': 31,
    '撑杆': 32,
    '支柱': 33,
    '断路器': 34,
    '无油衬套': 35,
    '显示器支架': 36,
    '机床夹具': 37,
    '标准壳体': 38,
    '梯形丝杠': 39,
    '槽型光电传感器': 40,
    '步进电机': 41,
    '气动接头': 42,
    '气源处理元件': 43,
    '气缸': 44,
    '水平调节轮': 45,
    '油嘴': 46,
    '滚珠丝杠': 47,
    '滚珠丝杠支座组件': 48,
    '滚筒': 49,
    '滚轮': 50,
    '滚轮条': 51,
    '直线导轨': 52,
    '直线电机': 53,
    '直线电机模组': 54,
    '直线轴承': 55,
    '真空发生器': 56,
    '磁铁': 57,
    '管道配件': 58,
    '联轴器': 59,
    '脚杯': 60,
    '花键': 61,
    '螺柱': 62,
    '螺栓': 63,
    '螺母': 64,
    '螺纹套': 65,
    '螺钉': 66,
    '轴环': 67,
    '输送线': 68,
    '连接件': 69,
    '连接块': 70,
    '钢制直线模组': 71,
    '铝型材': 72,
    '铝型材框架': 73,
    '铝基座直线模组': 74,
    '铭牌': 75,
    '铰链': 76,
    '链条': 77,
    '门锁': 78,
    '齿轮': 79
}
"""
CHAR2LABEL = {
    'PLC': 0,  # Programmable Logic Controller(PLC)
    'V带轮': 1,  # V-Pulley
    '位移台': 2,  # Displacement Table
    '光纤传感器': 3,  # Fiber Sensor
    '卡销': 4,  # Cotter Pin
    '吊环': 5,  # Lifting Eye
    '同步带': 6,  # Timing Belt
    '固体环': 7,  # Solid Ring
    '垫圈': 8,  # Washer
    '多楔带轮': 9,  # Multi-Wedge Pulley
    '夹钳': 10,  # Clamp
    '定位导向零件': 11,  # Guide Part
    '定位销': 12,  # Locating Pin
    '定位销用衬套': 13,  # Pin Bushing
    '密封圈': 14,  # Seal Ring
    '导向轴': 15,  # Guide Shaft
    '导向轴支座': 16,  # Shaft Bearing
    '导轨内嵌式直线模组': 17,  # Rail Linear Module
    '工业滑轨': 18,  # Slide Rail
    '带座轴承': 19,  # Pillow Block
    '带挡块螺钉': 20,  # Stopper Screw
    '平皮带': 21,  # Flat Belt
    '平键': 22,  # Flat Key
    '弹簧': 23,  # Spring
    '悬臂销': 24,  # Cantilever Pin
    '手柄': 25,  # Handle
    '拉手': 26,  # Pull Handle
    '按钮开关': 27,  # Button Switch
    '挡圈': 28,  # Retaining Ring
    '接近传感器': 29,  # Proximity Sensor
    '控制阀': 30,  # Control Valve
    '插销': 31,  # Pin
    '撑杆': 32,  # Stay Rod
    '支柱': 33,  # Support
    '断路器': 34,  # Breaker
    '无油衬套': 35,  # Oil-Free Bushing
    '显示器支架': 36,  # Monitor Bracket
    '机床夹具': 37,  # Machine Fixture
    '标准壳体': 38,  # Standard Housing
    '梯形丝杠': 39,  # Lead Screw
    '槽型光电传感器': 40,  # Slot Sensor
    '步进电机': 41,  # Stepper Motor
    '气动接头': 42,  # Pneumatic Fitting
    '气源处理元件': 43,  # Pneumatic Part
    '气缸': 44,  # Cylinder
    '水平调节轮': 45,  # Adjust Wheel
    '油嘴': 46,  # Oil Nozzle
    '滚珠丝杠': 47,  # Ball Screw
    '滚珠丝杠支座组件': 48,  # Ball Screw Support
    '滚筒': 49,  # Drum
    '滚轮': 50,  # Roller
    '滚轮条': 51,  # Roller Bar
    '直线导轨': 52,  # Linear Rail
    '直线电机': 53,  # Linear Motor
    '直线电机模组': 54,  # Linear Module
    '直线轴承': 55,  # Linear Bearing
    '真空发生器': 56,  # Vacuum Pump
    '磁铁': 57,  # Magnet
    '管道配件': 58,  # Pipe Fitting
    '联轴器': 59,  # Coupling
    '脚杯': 60,  # Foot Cup
    '花键': 61,  # Spline
    '螺柱': 62,  # Stud
    '螺栓': 63,  # Bolt
    '螺母': 64,  # Nut
    '螺纹套': 65,  # Thread Insert
    '螺钉': 66,  # Screw
    '轴环': 67,  # Shaft Ring
    '输送线': 68,  # Conveyor
    '连接件': 69,  # Connector
    '连接块': 70,  # Block
    '钢制直线模组': 71,  # Steel Module
    '铝型材': 72,  # Aluminum Profile
    '铝型材框架': 73,  # Aluminum Frame
    '铝基座直线模组': 74,  # Aluminum Module
    '铭牌': 75,  # Nameplate
    '铰链': 76,  # Hinge
    '链条': 77,  # Chain
    '门锁': 78,  # Lock
    '齿轮': 79  # Gear
}
"""

def _char_to_label(char):#返回指定字符所对应的下标
    return CHAR2LABEL[char]

class CAD80(BaseDataset):
    @staticmethod
    def num_classes():#返回类的数量
        return 80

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
            """
            train_files, val_files = train_test_split(
                file_paths, test_size=0.2, random_state=42, stratify=labels,
            )
            """
            train_files=file_paths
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
"""
磁力扣
减震材料
密封扣
工业电源
搭扣
"""